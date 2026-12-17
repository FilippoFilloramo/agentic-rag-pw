# src/services/ingest_service.py — dagli articoli ai chunk di una vista dell'indice
import bisect
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any

from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Document, DocumentChunk
from src.exceptions import DimensioneErrataError
from src.lib.chunking import chunk_spans
from src.lib.corpus import e_abrogato, intestazione
from src.llm.embedding import Embedder


@dataclass
class Chunk:
    """Un chunk pronto per l'indice, prima dell'embedding."""

    id: str
    document_id: str
    chunk_index: int
    vista: str
    content: str
    percorso: list[str]
    visibility: str
    metadata: dict[str, Any] = field(default_factory=dict)


def indicizzabile(doc: Document) -> bool:
    """Un articolo entra nell'indice se ha un testo e non è abrogato."""
    return bool(doc.testo.strip()) and not e_abrogato(doc.testo)


def chunks_fixed(documenti: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    """La vista `fixed`: il testo continuo di ogni decreto, tagliato a lunghezza fissa.

    Gli articoli si mettono in fila, ognuno con la sua intestazione, e il chunking passa sopra i
    confini fra un articolo e l'altro: è il chunking che non guarda la struttura. Di ogni
    chunk si tiene l'articolo da cui comincia (per la citazione) e quelli che tocca.

    Un chunk non mette mai insieme livelli di visibilità diversi: il testo continuo si
    costruisce per decreto E per livello. Con il corpus di oggi, tutto pubblico, è un testo per
    decreto; con un documento riservato, il riservato non finisce dentro un chunk pubblico.
    """
    ordinati = sorted((d for d in documenti if indicizzabile(d)), key=lambda d: d.ordine)
    chunks: list[Chunk] = []
    contatori: dict[str, int] = {}
    for (sigla, livello), gruppo in groupby(ordinati, key=lambda d: (d.sigla, d.visibility)):
        articoli = list(gruppo)
        inizi: list[int] = []
        pezzi: list[str] = []
        posizione = 0
        for a in articoli:
            blocco = f"{intestazione(a.numero, a.rubrica)}\n{a.testo}\n\n"
            inizi.append(posizione)
            pezzi.append(blocco)
            posizione += len(blocco)
        testo = "".join(pezzi)
        for inizio, fine in chunk_spans(testo, chunk_size, overlap):
            primo = bisect.bisect_right(inizi, inizio) - 1
            ultimo = bisect.bisect_left(inizi, fine) - 1
            articolo = articoli[primo]
            n = contatori.get(sigla, 0)
            contatori[sigla] = n + 1
            chunks.append(
                Chunk(
                    id=f"fixed:{sigla}:{n:05d}",
                    document_id=articolo.id,
                    chunk_index=n,
                    vista="fixed",
                    content=testo[inizio:fine].strip(),
                    percorso=[*articolo.percorso, articolo.numero],
                    visibility=livello,
                    metadata={
                        "sigla": sigla,
                        "articolo": articolo.numero,
                        "articoli": [a.id for a in articoli[primo : ultimo + 1]],
                    },
                )
            )
    return chunks


class IngestService:
    """Porta i chunk di una vista dentro l'indice: vettorizza a lotti, salva."""

    LOTTO = 256  # quanti chunk per giro di embedding e di scrittura

    def __init__(self, session: AsyncSession, embedder: Embedder) -> None:
        self.session = session
        self.embedder = embedder

    async def dimensione_nel_database(self) -> int:
        """La dimensione della colonna `embedding`, come l'ha creata la migrazione."""
        dim = await self.session.scalar(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
            )
        )
        return int(dim or 0)

    async def controlla_dimensione(self) -> None:
        """Vettori da 1536 in una colonna da 384 non entrano: meglio dirlo prima di calcolarli."""
        nel_db = await self.dimensione_nel_database()
        if nel_db != self.embedder.dimensione:
            raise DimensioneErrataError(
                f"il database ha vettori da {nel_db}, l'embedder configurato "
                f"({self.embedder.modello}) da {self.embedder.dimensione}: controlla DATABASE_URL "
                "(rag per l'embedder locale, rag_openai per quello di OpenAI)"
            )

    async def scrivi_vista(
        self,
        vista: str,
        chunks: list[Chunk],
        avanzamento: Callable[[int, int], None] | None = None,
    ) -> int:
        """Sostituisce la vista: i chunk di prima si cancellano, nella stessa transazione.

        O la vista è nell'indice tutta, o resta quella di prima: un errore a metà non lascia un
        indice con metà dei chunk.
        """
        await self.session.execute(delete(DocumentChunk).where(DocumentChunk.vista == vista))
        for inizio in range(0, len(chunks), self.LOTTO):
            lotto = chunks[inizio : inizio + self.LOTTO]
            vettori = await self.embedder.embed([f.content for f in lotto])
            self.session.add_all(
                [
                    DocumentChunk(
                        id=f.id,
                        document_id=f.document_id,
                        chunk_index=f.chunk_index,
                        vista=f.vista,
                        livello=0,
                        percorso=f.percorso,
                        content=f.content,
                        embedding=v,
                        chunk_metadata=f.metadata,
                        visibility=f.visibility,
                    )
                    for f, v in zip(lotto, vettori, strict=True)
                ]
            )
            await self.session.flush()
            if avanzamento is not None:
                avanzamento(inizio + len(lotto), len(chunks))
        await self.session.commit()
        return len(chunks)
