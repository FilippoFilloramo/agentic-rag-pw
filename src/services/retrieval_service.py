# src/services/retrieval_service.py — il recupero, fra i chunk che il ruolo può leggere
import re
from typing import Any

from pydantic import BaseModel
from sqlalchemy import Row
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visible_to
from src.lib.golden import normalizza
from src.llm.embedding import Embedder
from src.llm.rerank import Reranker
from src.services.rag_config import RAGConfig

# Quanti candidati pesca ogni ramo quando dopo c'è una fusione o un reranker: abbastanza da
# dare al secondo stadio qualcosa da riordinare, ed è il tetto di ciò che il secondo stadio vede.
CANDIDATI = 50
RRF_COSTANTE = 60  # la costante canonica della Reciprocal Rank Fusion

# Le parole che stanno in ogni domanda e non ne distinguono nessuna: in un OR allargherebbero
# il ramo lessicale a tutto il corpus. Le parole vuote vere ("il", "di") le toglie già Postgres.
VUOTE = frozenset(
    "che cosa come quale quali quanto quanti qual chi dove del della dei delle con per tra fra "
    "non piu deve devono puo possono sono essere prevede prevista previsto stabilisce".split()
)
# "articolo 106", "art. 106-bis": il codice del dominio, quando la domanda lo nomina
LATINI = "bis|ter|quater|quinquies|sexies|septies|octies|novies|decies"
CODICE = re.compile(rf"\b(?:articolo|art\.?)\s*(\d+(?:[-\s](?:{LATINI}))?)", re.IGNORECASE)


def termini(domanda: str) -> str:
    """La domanda come OR dei suoi termini, nella sintassi di `websearch_to_tsquery`.

    Data così com'è, quella funzione mette i termini in AND: quasi nessun chunk contiene
    tutte le parole di una domanda intera, e il ramo lessicale restituisce zero.
    """
    parole = [p for p in re.findall(r"\w+", normalizza(domanda)) if len(p) > 2 and p not in VUOTE]
    return " or ".join(dict.fromkeys(parole))


def frase_articolo(domanda: str) -> str | None:
    """Il riferimento a un articolo come frase, `art <-> 106`, se la domanda lo nomina.

    "art" e non "articolo": nel corpo di un decreto "articolo 106" è sempre un rimando, mentre
    l'articolo stesso porta l'intestazione "Art. 106." e non si autocita. Cercare il codice
    come lo scrive chi cita trova le citazioni, non la cosa citata; e lo stemmer italiano tiene
    "art" e "articol" separati. Il trattino resta: "106-bis" si indicizza come "106-bis".
    """
    trovato = CODICE.search(domanda)
    if trovato is None:
        return None
    return '"art ' + re.sub(r"\s+", "-", trovato.group(1)) + '"'


class RetrievalResult(BaseModel):
    chunk_id: str
    document_id: str | None
    content: str
    similarity: float  # il punteggio dell'ultimo stadio che l'ha ordinato: coseno, rango, RRF
    metadata: dict[str, Any] = {}


def fondi_rrf(classifiche: list[list[RetrievalResult]]) -> list[RetrievalResult]:
    """Reciprocal Rank Fusion: si sommano gli inversi delle posizioni, non i punteggi.

    Il coseno sta fra -1 e 1, il rango del full-text non ha un massimo: sommati, vincerebbe in
    silenzio la scala più grande. Le posizioni invece sono confrontabili. A parità, l'id.
    """
    punti: dict[str, float] = {}
    primo: dict[str, RetrievalResult] = {}
    for classifica in classifiche:
        for posizione, r in enumerate(classifica, start=1):
            punti[r.chunk_id] = punti.get(r.chunk_id, 0.0) + 1.0 / (RRF_COSTANTE + posizione)
            primo.setdefault(r.chunk_id, r)
    ordine = sorted(punti, key=lambda c: (-punti[c], c))
    return [primo[c].model_copy(update={"similarity": punti[c]}) for c in ordine]


class RetrievalService:
    """Il recupero su una vista dell'indice, con il ramo che la configurazione sceglie.

    Ogni ricerca chiede il ruolo: una ricerca senza filtro dei permessi non esiste, in nessun
    ramo, così nessun percorso del codice la può usare per sbaglio.
    """

    # Il filtro dei permessi sta DENTRO la query: il database non restituisce nemmeno i
    # chunk che questo ruolo non può leggere. Filtrare dopo, nel codice, vorrebbe dire
    # chiedere k chunk, buttare i riservati e consegnarne meno di k; e vorrebbe dire che
    # un testo riservato è comunque passato per la memoria del processo.
    # L'ordine ha un secondo criterio, l'id: a parità di distanza, lo stesso ordine ogni volta.
    # Più viste insieme sono l'albero collassato di RAPTOR: foglie e riassunti nella stessa
    # classifica, e il filtro dei permessi vale per gli uni e per gli altri.
    SQL = sql(
        """
        SELECT id, document_id, content, chunk_metadata,
               1 - (embedding <=> CAST(:q AS vector)) AS similarity
        FROM document_chunks
        WHERE vista = ANY(:viste)
          AND visibility = ANY(:livelli)
          AND 1 - (embedding <=> CAST(:q AS vector)) >= :soglia
        ORDER BY embedding <=> CAST(:q AS vector), id
        LIMIT :k
        """
    )

    # Il ramo lessicale, con lo stesso filtro dei permessi. Prima i chunk che contengono la
    # frase dell'articolo, se la domanda ne nomina uno; fra loro, e dopo di loro, il rango.
    SQL_LESSICALE = sql(
        """
        SELECT id, document_id, content, chunk_metadata,
               ts_rank_cd(testo_ricerca, websearch_to_tsquery('italian', :rango)) AS similarity
        FROM document_chunks
        WHERE vista = ANY(:viste)
          AND visibility = ANY(:livelli)
          AND testo_ricerca @@ websearch_to_tsquery('italian', :filtro)
        ORDER BY testo_ricerca @@ websearch_to_tsquery('italian', :frase) DESC,
                 similarity DESC, id
        LIMIT :k
        """
    )

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def search_for_user(
        self,
        query_vec: list[float],
        role: str,
        *,
        vista: str,
        top_k: int,
        soglia: float,
        riassunti: bool = False,
    ) -> list[RetrievalResult]:
        """I chunk più vicini FRA QUELLI che questo ruolo può leggere, in una vista.

        Sotto la soglia non torna niente: una lista vuota è una risposta, e il chiamante deve
        poterla distinguere da cinque chunk irrilevanti.
        """
        righe = await self.session.execute(
            self.SQL,
            {
                "q": str(query_vec),
                "viste": [vista, "raptor"] if riassunti else [vista],
                "livelli": visible_to(role),
                "soglia": soglia,
                "k": top_k,
            },
        )
        return [_risultato(r) for r in righe]

    async def search_lexical_for_user(
        self, domanda: str, role: str, *, vista: str, top_k: int, riassunti: bool = False
    ) -> list[RetrievalResult]:
        """I chunk che contengono le parole della domanda, in OR, fra quelli del ruolo."""
        parole, frase = termini(domanda), frase_articolo(domanda)
        filtro = " or ".join(x for x in (parole, frase) if x)
        if not filtro:
            return []  # una domanda fatta solo di parole vuote non trova niente per parole
        righe = await self.session.execute(
            self.SQL_LESSICALE,
            {
                "rango": parole or filtro,
                "filtro": filtro,
                "frase": frase or filtro,
                "viste": [vista, "raptor"] if riassunti else [vista],
                "livelli": visible_to(role),
                "k": top_k,
            },
        )
        return [_risultato(r) for r in righe]

    async def recupera(
        self,
        cfg: RAGConfig,
        domanda: str,
        role: str,
        *,
        embedder: Embedder,
        soglia: float,
        reranker: Reranker | None = None,
        ricerche: list[str] | None = None,
        lessicale: str | None = None,
    ) -> list[RetrievalResult]:
        """I primi `cfg.k` chunk per la domanda, con gli interruttori della configurazione.

        `ricerche` sono i testi che il ramo vettoriale cerca al posto della domanda, quando una
        trasformazione li ha prodotti (più di uno con la multi-query: le classifiche si fondono
        per posizione). Il ramo lessicale cerca sulla domanda così come l'ha scritta chi chiede,
        perché una riformulazione può perdere i codici e i nomi che l'utente ha scritto; o su
        `lessicale`, quando chi chiama lo dà: la domanda multi-turno riscritta con la sua storia.
        """
        testi = ricerche or [domanda]
        fondere = cfg.rerank or cfg.recupero == "ibrido" or len(testi) > 1
        n = CANDIDATI if fondere else cfg.k
        classifiche: list[list[RetrievalResult]] = []
        if cfg.recupero != "lessicale":
            if len(testi) == 1:
                vettori = [await embedder.embed_one(testi[0])]
            else:
                vettori = await embedder.embed(testi)
            for vettore in vettori:
                classifiche.append(
                    await self.search_for_user(
                        vettore,
                        role,
                        vista=cfg.vista,
                        top_k=n,
                        soglia=soglia,
                        riassunti=cfg.riassunti,
                    )
                )
        if cfg.recupero != "vettoriale":
            classifiche.append(
                await self.search_lexical_for_user(
                    lessicale or domanda, role, vista=cfg.vista, top_k=n, riassunti=cfg.riassunti
                )
            )
        candidati = fondi_rrf(classifiche)[:n] if len(classifiche) > 1 else classifiche[0]
        if cfg.rerank:
            if reranker is None:
                raise ValueError("la configurazione chiede il rerank, e nessun reranker è dato")
            punti = await reranker.punteggi(domanda, [r.content for r in candidati])
            coppie = sorted(zip(punti, candidati, strict=True), key=lambda c: -c[0])
            candidati = [r.model_copy(update={"similarity": p}) for p, r in coppie]
        return candidati[: cfg.k]


def _risultato(r: Row[Any]) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=r.id,
        document_id=r.document_id,
        content=r.content,
        similarity=float(r.similarity),
        metadata=r.chunk_metadata or {},
    )
