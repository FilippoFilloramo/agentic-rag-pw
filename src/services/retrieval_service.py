# src/services/retrieval_service.py — la ricerca vettoriale, fra i chunk che il ruolo può leggere
from typing import Any

from pydantic import BaseModel
from sqlalchemy import text as sql
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visible_to


class RetrievalResult(BaseModel):
    chunk_id: str
    document_id: str | None
    content: str
    similarity: float
    metadata: dict[str, Any] = {}


class RetrievalService:
    """La ricerca vettoriale sui chunk di una vista dell'indice.

    C'è un metodo solo, e chiede il ruolo: una ricerca senza filtro dei permessi non esiste,
    così nessun percorso del codice la può usare per sbaglio.
    """

    # Il filtro dei permessi sta DENTRO la query: il database non restituisce nemmeno i
    # chunk che questo ruolo non può leggere. Filtrare dopo, nel codice, vorrebbe dire
    # chiedere k chunk, buttare i riservati e consegnarne meno di k; e vorrebbe dire che
    # un testo riservato è comunque passato per la memoria del processo.
    # L'ordine ha un secondo criterio, l'id: a parità di distanza, lo stesso ordine ogni volta.
    SQL = sql(
        """
        SELECT id, document_id, content, chunk_metadata,
               1 - (embedding <=> CAST(:q AS vector)) AS similarity
        FROM document_chunks
        WHERE vista = :vista
          AND visibility = ANY(:livelli)
          AND 1 - (embedding <=> CAST(:q AS vector)) >= :soglia
        ORDER BY embedding <=> CAST(:q AS vector), id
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
    ) -> list[RetrievalResult]:
        """I chunk più vicini FRA QUELLI che questo ruolo può leggere, in una vista.

        Prende il **vettore**, non la domanda: vettorizzare è compito di chi chiama, e così la
        stessa ricerca serve il servizio e il banco senza pagare due volte lo stesso embedding.

        Sotto la soglia non torna niente: una lista vuota è una risposta, e il chiamante deve
        poterla distinguere da cinque chunk irrilevanti.
        """
        righe = await self.session.execute(
            self.SQL,
            {
                "q": str(query_vec),
                "vista": vista,
                "livelli": visible_to(role),
                "soglia": soglia,
                "k": top_k,
            },
        )
        return [
            RetrievalResult(
                chunk_id=r.id,
                document_id=r.document_id,
                content=r.content,
                similarity=float(r.similarity),
                metadata=r.chunk_metadata or {},
            )
            for r in righe
        ]
