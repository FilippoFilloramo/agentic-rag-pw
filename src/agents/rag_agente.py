# src/agents/rag_agente.py — l'agentic RAG: il recupero diventa uno strumento dell'agente
import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.agents.loop import run_agent
from src.agents.registry import Tool
from src.llm.client import LLMProvider
from src.llm.contatore import ContatoreLLM
from src.llm.embedding import Embedder
from src.llm.prompt import load_prompt
from src.llm.types import Message
from src.observability.cost_tracker import Listino
from src.services.rag_config import RAGConfig, Recupero
from src.services.rag_service import RIFIUTO, id_stabile
from src.services.retrieval_service import RetrievalResult, RetrievalService

PROMPT_AGENTE = "agente_rag_v1"
# Il ramo di ogni ricerca dell'agente: il lessicale, che sul corpus normativo è il più forte.
# L'agente scrive lui la domanda con cui cercare, quindi qui non c'è una «domanda originale»
# da proteggere: la sua riformulazione è la ricerca.
RECUPERO_AGENTE: Recupero = "lessicale"
NESSUNO = "Nessun passaggio trovato per questa ricerca."
CITAZIONE = re.compile(r"\[((?:fixed|hierarchical|contextual|raptor):[^\]\s]+)\]")
VistaAgente = Literal["fixed", "hierarchical", "contextual", "raptor"]


class ArgomentiCerca(BaseModel):
    """Gli argomenti che il modello può scrivere: la domanda e la vista. Il ruolo no.

    `extra="forbid"`: un campo in più (un «ruolo», un «livello») non viene ignorato, viene
    rifiutato, e il modello riceve l'errore di validazione come osservazione.
    """

    model_config = ConfigDict(extra="forbid")

    domanda: str = Field(
        min_length=3,
        max_length=400,
        description="che cosa cercare, con le parole della norma; il numero dell'articolo se "
        "la domanda lo nomina",
    )
    vista: VistaAgente = Field(
        description="contextual: il taglio fisso con una frase che dice da quale decreto e "
        "articolo viene; hierarchical: un passaggio per articolo o comma, con l'intestazione; "
        "raptor: i passaggi della hierarchical più i riassunti di gruppi di passaggi, per le "
        "domande d'insieme; fixed: il testo tagliato a lunghezza fissa"
    )


def config_della_vista(vista: VistaAgente) -> RAGConfig:
    """La configurazione di una ricerca dell'agente: `raptor` è l'albero collassato."""
    if vista == "raptor":
        return RAGConfig(vista="hierarchical", recupero=RECUPERO_AGENTE, riassunti=True)
    return RAGConfig(vista=vista, recupero=RECUPERO_AGENTE)


def etichetta(p: RetrievalResult) -> str:
    return (
        f"[{p.chunk_id}] (decreto: {p.metadata.get('sigla', '?')}, "
        f"dall'articolo: {p.metadata.get('articolo', '?')})\n{p.content}"
    )


@dataclass
class Ricerca:
    domanda: str
    vista: str
    chunks: list[RetrievalResult]


@dataclass
class EsitoAgente:
    """Che cosa ha fatto l'agente: la risposta, come si è fermato, che cosa ha cercato."""

    risposta: str
    uscita: str  # "model" | "max_steps" | "budget"
    passi: int
    ricerche: list[Ricerca] = field(default_factory=list)
    fonti: list[RetrievalResult] = field(default_factory=list)  # i chunk citati davvero
    chiamate: int = 0
    tokens_ingresso: int = 0
    tokens_uscita: int = 0
    costo_usd: Decimal = Decimal("0")

    @property
    def astenuta(self) -> bool:
        """Una risposta che non c'è: l'astensione detta, o un'uscita dal ciclo senza risposta."""
        return self.uscita != "model" or RIFIUTO in self.risposta


def strumento_cerca(
    servizio: RetrievalService,
    ruolo: str,
    embedder: Embedder,
    soglia: float,
    ricerche: list[Ricerca],
) -> Tool:
    """Lo strumento `cerca`, costruito PER un ruolo, prima del ciclo.

    Il ruolo sta nella chiusura, non negli argomenti: il modello vede `domanda` e `vista`, e
    non ha un campo in cui scrivere chi è l'utente. Il filtro dei permessi resta nella query.
    """

    async def esegui(args: ArgomentiCerca) -> str:
        risultati = await servizio.recupera(
            config_della_vista(args.vista), args.domanda, ruolo, embedder=embedder, soglia=soglia
        )
        ricerche.append(Ricerca(args.domanda, args.vista, risultati))
        return "\n\n".join(etichetta(p) for p in risultati) if risultati else NESSUNO

    return Tool(
        name="cerca",
        description="Cerca nei decreti (Testo Unico Bancario, decreto antiriciclaggio, decreto "
        "sui servizi di pagamento) i passaggi pertinenti a una domanda. Restituisce al più "
        "cinque passaggi, ciascuno con il suo identificativo fra parentesi quadre.",
        args_model=ArgomentiCerca,
        run=esegui,
        senza_dati=frozenset({NESSUNO}),
    )


def chiave_agente(domanda: str) -> str:
    """La chiave del run: ogni passo chiede al modello con «<chiave>:passo-N»."""
    return f"agente:{id_stabile(domanda)}"


async def rispondi_con_agente(
    domanda: str,
    ruolo: str,
    *,
    servizio: RetrievalService,
    embedder: Embedder,
    llm: LLMProvider,
    soglia: float,
    max_passi: int,
    budget_usd: Decimal,
    listino: Listino,
) -> EsitoAgente:
    """L'agente risponde alla domanda di chi ha questo ruolo, entro un tetto e un budget.

    `ruolo` lo passa chi invoca, preso dal token verificato; `max_passi` e `budget_usd` li
    decide chi invoca, non il modello. Il contatore dà il costo di ogni passo: dal vivo quello
    vero, in replay quello che avrebbe con i prezzi della configurazione, così il budget si
    ferma nello stesso punto nei due flussi.
    """
    contatore = ContatoreLLM(llm, listino)
    ricerche: list[Ricerca] = []
    messaggi = [
        Message(role="system", content=load_prompt(PROMPT_AGENTE)),
        Message(role="user", content=domanda),
    ]
    run = await run_agent(
        messaggi,
        [strumento_cerca(servizio, ruolo, embedder, soglia, ricerche)],
        contatore,
        chiave=chiave_agente(domanda),
        max_steps=max_passi,
        budget_usd=budget_usd,
    )
    visti = {p.chunk_id: p for r in ricerche for p in r.chunks}
    citati = list(dict.fromkeys(c for c in CITAZIONE.findall(run.reply) if c in visti))
    return EsitoAgente(
        risposta=run.reply,
        uscita=run.stopped_by,
        passi=run.steps,
        ricerche=ricerche,
        fonti=[visti[c] for c in citati],
        chiamate=contatore.chiamate,
        tokens_ingresso=contatore.tokens_ingresso,
        tokens_uscita=contatore.tokens_uscita,
        costo_usd=contatore.costo_usd,
    )
