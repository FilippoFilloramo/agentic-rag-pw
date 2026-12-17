# src/agents/loop.py — il ciclo dell'agente: chiede al modello, esegue gli strumenti, si ferma
import json
import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal
from difflib import get_close_matches
from uuid import uuid4

from pydantic import ValidationError

from src.agents.registry import Tool, impronta
from src.llm.client import LLMProvider
from src.llm.types import Message, ToolCall

logger = logging.getLogger(__name__)


@dataclass
class RunResult:
    run_id: str
    reply: str = ""
    steps: int = 0
    tool_calls: list[str] = field(default_factory=list)
    stopped_by: str = ""  # "model" | "max_steps" | "budget"
    cost_usd: Decimal = Decimal("0")


async def run_agent(
    messaggi: list[Message],
    tools: list[Tool],
    llm: LLMProvider,
    *,
    chiave: str,
    max_steps: int,
    budget_usd: Decimal,
) -> RunResult:
    """Chiama il modello finché chiede strumenti, poi ritorna la sua risposta.

    Il tetto ai passi e il budget li decide chi invoca l'agente, non il modello. Il ruolo di chi
    chiede non è fra gli argomenti di nessuno strumento: sta nelle funzioni che chi invoca ha
    costruito per lui, prima del ciclo.

    `chiave` identifica il run in modo stabile («agente:Q-03»): ogni passo chiede al modello
    con la chiave «<chiave>:passo-<n>», ed è così che il replay ritrova una traiettoria
    registrata, passo per passo.
    """
    messaggi = list(messaggi)  # la lista di chi chiama non si tocca
    by_name = {t.name: t for t in tools}  # il dispatch vede SOLO gli strumenti offerti
    schemi = [t.spec() for t in tools]
    run = RunResult(run_id=str(uuid4()))

    for _ in range(max_steps):
        run.steps += 1
        risposta = await llm.complete(
            messaggi, max_tokens=500, tools=schemi or None, chiave=f"{chiave}:passo-{run.steps}"
        )
        run.cost_usd += risposta.cost_usd

        if not risposta.tool_calls:  # uscita 1: ha risposto
            run.stopped_by = "model"
            run.reply = risposta.content
            return run
        if run.cost_usd > budget_usd:  # uscita 3: il budget, prima di altri strumenti
            run.stopped_by = "budget"
            run.reply = (
                "Ho interrotto l'elaborazione perché la richiesta ha superato il "
                "budget previsto. Prova a formularla in modo più circoscritto."
            )
            return run

        # PRIMA l'assistente con le chiamate, poi i risultati: altrimenti l'API rifiuta
        messaggi.append(
            Message(role="assistant", content=risposta.content, tool_calls=risposta.tool_calls)
        )
        for call in risposta.tool_calls:
            esito = await esegui_e_registra(by_name, call, run)
            messaggi.append(Message(role="tool", tool_call_id=call.id, content=esito))

    run.stopped_by = "max_steps"  # uscita 2: tetto raggiunto, NON è una risposta
    run.reply = (
        "Non ho completato la richiesta entro i passi previsti: la risposta non c'è. "
        "Riformula la domanda in modo più specifico, o dividila in domande più semplici."
    )
    return run


async def esegui_e_registra(by_name: dict[str, Tool], call: ToolCall, run: RunResult) -> str:
    """Esegue uno strumento e ne lascia la riga di traccia: identificativi, non contenuti."""
    run.tool_calls.append(call.name)
    tool = by_name.get(call.name)
    inizio = time.perf_counter()
    esito = await _execute(by_name, call)
    logger.info(
        "agent_step",
        extra={
            "run_id": run.run_id,
            "step": run.steps,
            "tool": call.name,
            "tool_args": argomenti_per_il_log(call.arguments),
            "result_kind": tipo_esito(tool, esito),
            "result_len": len(esito),
            "duration_ms": int((time.perf_counter() - inizio) * 1000),
        },
    )
    return esito


def argomenti_per_il_log(argomenti: str) -> object:
    """Quali campi, quanto lunghi e se si ripetono: non il loro valore."""
    try:
        valori = json.loads(argomenti)
    except ValueError:
        return "<non leggibili>"
    if not isinstance(valori, dict):
        return "<non leggibili>"
    return {
        campo: v if isinstance(v, int | float) else f"{len(str(v))} car. #{impronta(str(v))}"
        for campo, v in valori.items()
    }


def tipo_esito(tool: Tool | None, esito: str) -> str:
    """Il tipo del risultato al posto del suo testo: basta a separare strumento e dato sbagliati."""
    if tool is None or esito.startswith("ERRORE"):
        return "errore"
    return "vuoto" if esito in tool.senza_dati else "ok"


async def _execute(by_name: dict[str, Tool], call: ToolCall) -> str:
    tool = by_name.get(call.name)
    if tool is None:
        # Il modello ha inventato un nome. Glielo diciamo, non solleviamo, e lo registriamo:
        # un nome inventato con insistenza è un segnale da guardare
        logger.warning("tool_inesistente", extra={"tool": call.name[:80]})
        vicini = get_close_matches(call.name, list(by_name), n=1)
        suggerimento = f"Forse intendevi '{vicini[0]}'. " if vicini else ""
        elenco = f"Strumenti disponibili: {', '.join(by_name)}." if len(by_name) <= 10 else ""
        return f"ERRORE: lo strumento '{call.name}' non esiste. {suggerimento}{elenco}".strip()
    try:
        args = tool.args_model.model_validate_json(call.arguments)
    except ValidationError as e:
        return f"ERRORE di validazione degli argomenti: {e.errors(include_url=False)}"
    try:
        return await tool.run(args)
    except Exception as e:
        # uno strumento che fallisce è un'osservazione, non un 500; nel log il tipo
        # dell'errore e non il traceback, che porta con sé l'SQL e i parametri
        logger.error("tool_fallito", extra={"tool": tool.name, "errore": type(e).__name__})
        return (
            f"ERRORE: lo strumento '{tool.name}' non ha potuto completare l'operazione. "
            "Non riprovare la stessa chiamata: riferisci all'utente che il dato ora non è "
            "disponibile."
        )
