# src/services/rag_service.py — il RAG di partenza: cerca per ruolo, genera citando, o si astiene
import asyncio
import hashlib
import logging
import re
import time
from dataclasses import dataclass, field
from decimal import Decimal

from src.auth.deps import UserContext
from src.exceptions import LLMProviderError
from src.lib.golden import id_della_domanda, normalizza
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.rerank import Reranker
from src.llm.types import Message
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import RetrievalResult, RetrievalService
from src.services.trasformazioni import serve_trasformazione, testi_di_ricerca
from src.types.domanda import Fonte

logger = logging.getLogger(__name__)

# La configurazione di partenza: chunking fisso, solo ricerca vettoriale. Il resto (quanti
# chunk, quale soglia) sta nella configurazione.
PARTENZA = RAGConfig()
VISTA_DI_PARTENZA = PARTENZA.vista
RICERCA_DI_PARTENZA = PARTENZA.recupero
PROMPT_SISTEMA = "rag_sistema_v1"
# La migliore configurazione fissa della prima giornata senza reranker, con il criterio del
# banco (hit@5, poi MRR, poi nDCG@5): il reranker la batte, ma con una decina di secondi di
# latenza per domanda su CPU, e per questo è un'estensione.
MIGLIORE = RAGConfig(vista="contextual", recupero="lessicale")

RIFIUTO = "Non ho trovato informazioni sufficienti nei documenti disponibili."
MARCATORE = re.compile(r"\[fonte-(\d+)\]")


def contesto(chunks: list[RetrievalResult]) -> str:
    """I chunk etichettati: senza etichette, il modello non sa quale citare."""
    return "\n\n".join(
        f"[fonte-{i}] (decreto: {p.metadata.get('sigla', '?')}, "
        f"dall'articolo: {p.metadata.get('articolo', '?')})\n{p.content}"
        for i, p in enumerate(chunks, start=1)
    )


def messaggi_rag(prompt: str, domanda: str, chunks: list[RetrievalResult]) -> list[Message]:
    """I messaggi che il modello riceve. Una funzione sola li costruisce, per il servizio e per
    chi registra le risposte: se divergessero, il replay non riconoscerebbe i suoi messaggi."""
    return [
        Message(role="system", content=prompt),
        Message(role="user", content=f"CONTESTO\n{contesto(chunks)}\n\nDOMANDA\n{domanda}"),
    ]


def id_stabile(domanda: str) -> str:
    """L'id della domanda nel golden set, se c'è; altrimenti un'impronta del suo testo."""
    id_caso = id_della_domanda(domanda)
    if id_caso is not None:
        return id_caso
    return "domanda-" + hashlib.sha256(normalizza(domanda).encode("utf-8")).hexdigest()[:12]


def chiave_risposta(
    domanda: str, config: RAGConfig = PARTENZA, prompt: str = PROMPT_SISTEMA
) -> str:
    """La chiave stabile della risposta: la domanda, la configurazione, il prompt.

    Non il testo del prompt: il prompt contiene i chunk recuperati, e basterebbe un chunking
    diverso a far mancare la risposta senza dire perché. Le risposte del RAG di partenza
    tengono la loro chiave breve, qualunque sia il k.
    """
    if RAGConfig(**{**config.model_dump(), "k": PARTENZA.k}) == PARTENZA and (
        prompt == PROMPT_SISTEMA
    ):
        return f"risposta_base:{id_stabile(domanda)}"
    return f"risposta:{prompt}:{config.nome}:{id_stabile(domanda)}"


def citazioni(risposta: str, chunks: list[RetrievalResult]) -> list[Fonte]:
    """Le fonti che la risposta cita davvero, una volta ciascuna, nell'ordine in cui compaiono."""
    usate: list[Fonte] = []
    viste: set[str] = set()
    for numero in MARCATORE.findall(risposta):
        indice = int(numero) - 1
        if not 0 <= indice < len(chunks):
            continue  # un marcatore inventato non diventa una fonte
        p = chunks[indice]
        if p.chunk_id in viste:
            continue
        viste.add(p.chunk_id)
        usate.append(
            Fonte(
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                articolo=p.metadata.get("articolo"),
                estratto=p.content[:200],
                similarita=round(p.similarity, 4),
            )
        )
    return usate


@dataclass
class Esito:
    """Cosa esce dal RAG. Quando il modello non si chiama, zero è il costo vero."""

    risposta: str
    fonti: list[Fonte]
    astenuta: bool
    chunks: list[RetrievalResult]
    tokens: int = 0
    costo_usd: Decimal = Decimal("0")
    degradata: bool = False
    provenienza: dict[str, str] | None = None
    contesto_cambiato: bool = False
    tempi_ms: dict[str, int] = field(default_factory=dict)


class RAGService:
    """Vettorizza la domanda, recupera per ruolo, genera con le citazioni, misura le fasi."""

    TIMEOUT_GENERAZIONE_S = 60

    def __init__(
        self,
        retrieval: RetrievalService,
        embedder: Embedder,
        llm: LLMProvider,
        prompt: str,
        *,
        config: RAGConfig,
        soglia: float,
        reranker: Reranker | None = None,
        nome_prompt: str = PROMPT_SISTEMA,
    ) -> None:
        self.retrieval = retrieval
        self.embedder = embedder
        self.llm = llm
        self.prompt = prompt
        self.config = config
        self.soglia = soglia
        self.reranker = reranker
        self.nome_prompt = nome_prompt

    async def recupera(self, domanda: str, role: str) -> list[RetrievalResult]:
        ricerche = None
        if serve_trasformazione(
            self.config.trasformazione, domanda, [], self.config.trasformazione_condizionale
        ):  # la domanda, trasformata dal modello
            ricerche = await testi_di_ricerca(self.config.trasformazione, domanda, [], self.llm)
        return await self.retrieval.recupera(
            self.config,
            domanda,
            role,
            embedder=self.embedder,
            soglia=self.soglia,
            reranker=self.reranker,
            ricerche=ricerche,
        )

    async def rispondi(self, domanda: str, user: UserContext) -> Esito:
        inizio = time.perf_counter()
        chunks = await self.recupera(domanda, user.role)
        recupero_ms = int((time.perf_counter() - inizio) * 1000)

        if not chunks:
            # niente sopra la soglia: il modello non si chiama, e l'astensione non costa
            esito = Esito(RIFIUTO, [], astenuta=True, chunks=[])
        else:
            esito = await self._genera(domanda, chunks)
        esito.tempi_ms = {
            "recupero_ms": recupero_ms,
            "totale_ms": int((time.perf_counter() - inizio) * 1000),
        }
        logger.info(
            "domanda_completata",
            extra={
                "username": user.username,
                "role": user.role,
                "chunk_ids": [p.chunk_id for p in chunks],  # gli id, mai il testo
                "astenuta": esito.astenuta,
                "degradata": esito.degradata,
                **esito.tempi_ms,
            },
        )
        return esito

    async def _genera(self, domanda: str, chunks: list[RetrievalResult]) -> Esito:
        messaggi = messaggi_rag(self.prompt, domanda, chunks)
        try:
            async with asyncio.timeout(self.TIMEOUT_GENERAZIONE_S):
                r = await self.llm.complete(
                    messaggi,
                    max_tokens=500,
                    chiave=chiave_risposta(domanda, self.config, self.nome_prompt),
                )
        except (LLMProviderError, TimeoutError):
            # Il fornitore non risponde: si consegnano i chunk, dichiarando che non è una
            # risposta. Una risposta non registrata in replay NON passa di qui: è un errore
            # di configurazione, non un guasto, e deve arrivare a chi chiama.
            logger.warning("generatore_non_disponibile")
            estratti = "\n\n".join(
                f"[fonte-{i}] {p.metadata.get('articolo', '')}\n{p.content}"
                for i, p in enumerate(chunks[:3], start=1)
            )
            testo = (
                "Risposta parziale: il servizio di sintesi non è disponibile. Seguono i "
                f"chunk più pertinenti alla domanda.\n\n{estratti}"
            )
            return Esito(testo, citazioni(testo, chunks), False, chunks, degradata=True)
        astenuta = RIFIUTO in r.content
        return Esito(
            risposta=r.content,
            fonti=[] if astenuta else citazioni(r.content, chunks),
            astenuta=astenuta,
            chunks=chunks,
            tokens=r.tokens_used,
            costo_usd=r.cost_usd,
            provenienza=r.provenienza,
            contesto_cambiato=r.contesto_cambiato,
        )
