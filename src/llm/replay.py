# src/llm/replay.py — il modello come dato: le risposte registrate in data/generati/*.jsonl
import json
import logging
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from src.exceptions import RispostaNonRegistrataError
from src.llm.types import LLMResponse, Message, ToolCall, ToolSpec, impronta_messaggi

logger = logging.getLogger(__name__)


class Provenienza(BaseModel):
    """Da dove viene un testo generato: chi l'ha scritto, quando, con quale prompt."""

    modello: str  # il modello che l'ha prodotto, come l'ha dichiarato il fornitore
    data: date
    prompt: str  # il nome del prompt di sistema, che sta in src/llm/prompts/
    impronta_prompt: str  # impronta_messaggi dei messaggi mandati: dice se oggi sono gli stessi
    messaggi: list[Message] = Field(default_factory=list)  # il prompt intero, per chi verifica
    note: str = ""


class RispostaRegistrata(BaseModel):
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tokens_ingresso: int = 0
    tokens_uscita: int = 0


class RigaArtefatto(BaseModel):
    """Una riga di un file in data/generati/: la chiave stabile, la risposta, la provenienza."""

    chiave: str
    risposta: RispostaRegistrata
    provenienza: Provenienza


def leggi_artefatti(cartella: Path) -> dict[str, RigaArtefatto]:
    """Tutte le righe di tutti i file .jsonl della cartella, per chiave.

    Una chiave ripetuta in due righe è un errore di chi ha generato gli artefatti: si ferma
    qui, invece di scegliere in silenzio una delle due.
    """
    righe: dict[str, RigaArtefatto] = {}
    for file in sorted(cartella.glob("*.jsonl")):
        for n, riga in enumerate(leggi_file(file), start=1):
            if riga.chiave in righe:
                raise ValueError(f"{file.name}:{n}: la chiave {riga.chiave} è già registrata")
            righe[riga.chiave] = riga
    return righe


def leggi_file(file: Path) -> list[RigaArtefatto]:
    """Le righe di un file di artefatti, nell'ordine; nessuna se il file non c'è."""
    if not file.exists():
        return []
    testi = file.read_text(encoding="utf-8").splitlines()
    return [RigaArtefatto.model_validate_json(t) for t in testi if t.strip()]


def scrivi_artefatti(file: Path, righe: list[RigaArtefatto]) -> None:
    """Una riga JSON per artefatto, in UTF-8 e con gli a capo LF su ogni sistema."""
    file.parent.mkdir(parents=True, exist_ok=True)
    testo = "".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in righe)
    file.write_bytes(testo.encode("utf-8"))


class ReplayProvider:
    """Restituisce le risposte registrate, cercandole per chiave. Non genera mai niente.

    Se la chiave non c'è alza RispostaNonRegistrataError: una risposta inventata, o quella di
    un'altra domanda, sarebbe peggio di un errore. Se la chiave c'è ma i messaggi di oggi non
    sono quelli registrati (un prompt cambiato, un contesto recuperato diverso), la risposta
    torna lo stesso, segnata con `contesto_cambiato`: le sue citazioni potrebbero non
    corrispondere più ai chunk di oggi.
    """

    def __init__(self, cartella: Path) -> None:
        self.cartella = cartella
        self.artefatti = leggi_artefatti(cartella) if cartella.exists() else {}

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        riga = self.artefatti.get(chiave)
        if riga is None:
            raise RispostaNonRegistrataError(chiave)
        cambiato = impronta_messaggi(messages) != riga.provenienza.impronta_prompt
        if cambiato:
            logger.warning("replay_contesto_cambiato", extra={"chiave": chiave})
        p = riga.provenienza
        return LLMResponse(
            content=riga.risposta.content,
            tool_calls=riga.risposta.tool_calls,
            tokens_ingresso=riga.risposta.tokens_ingresso,
            tokens_uscita=riga.risposta.tokens_uscita,
            model=f"replay:{p.modello}",
            provenienza={"modello": p.modello, "data": p.data.isoformat(), "prompt": p.prompt},
            contesto_cambiato=cambiato,
        )  # cost_usd resta zero: rileggere una risposta non costa niente
