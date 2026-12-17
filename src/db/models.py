# src/db/models.py — le due tabelle: gli articoli del corpus, e i chunk dell'indice
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import Computed, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from src.config import settings
from src.db.session import Base


class Document(Base):
    """Un articolo di un decreto, come sta in data/corpus.json."""

    __tablename__ = "documents"

    id: Mapped[str] = mapped_column(String(80), primary_key=True)  # "tub:art_106"
    sigla: Mapped[str] = mapped_column(String(32), index=True)  # il decreto: tub, pagamenti…
    ordine: Mapped[int] = mapped_column(Integer)  # la posizione dell'articolo nel decreto
    documento: Mapped[str] = mapped_column(String(200))  # il titolo del decreto
    eid: Mapped[str] = mapped_column(String(64))
    numero: Mapped[str] = mapped_column(String(32))  # "Art. 106."
    rubrica: Mapped[str] = mapped_column(Text)
    percorso: Mapped[list[str]] = mapped_column(JSONB, default=list)  # titolo, capo, sezione
    commi: Mapped[list[dict[str, str]]] = mapped_column(JSONB, default=list)
    testo: Mapped[str] = mapped_column(Text)
    visibility: Mapped[str] = mapped_column(String(32), default="public", server_default="public")


class DocumentChunk(Base):
    """Un chunk dell'indice. Una tabella sola per tutte le viste: la colonna `vista` dice
    con quale chunking è stato prodotto, e una ricerca ne guarda una per volta.

    Lo schema è già quello intero del corso: `livello` e `percorso` servono alle viste che
    arriveranno, `testo_ricerca` alla ricerca per parole. Nessuna giornata aggiunge colonne.
    """

    __tablename__ = "document_chunks"
    __table_args__ = (
        # il ramo lessicale: la colonna la calcola il database, quindi non diverge dal testo
        Index("ix_document_chunks_testo_ricerca", "testo_ricerca", postgresql_using="gin"),
        Index("ix_document_chunks_vista_document", "vista", "document_id"),
        # Sull'embedding nessun indice approssimato (HNSW): con qualche migliaio di chunk la
        # scansione esatta costa millisecondi, e dà lo stesso ordine a ogni giro e su ogni
        # macchina. Un indice approssimato cambierebbe i numeri del banco da una costruzione
        # all'altra, e con il filtro sulla vista potrebbe restituire meno di k chunk.
    )

    # deterministico, "fixed:tub:00042": la stessa costruzione dà gli stessi id, e un
    # artefatto registrato può riferirsi a un chunk senza che l'id cambi sotto i piedi
    id: Mapped[str] = mapped_column(String(120), primary_key=True)
    # l'articolo da cui il chunk comincia; vuoto per un chunk che riassume più articoli
    document_id: Mapped[str | None] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=True, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    vista: Mapped[str] = mapped_column(String(32), index=True)  # fixed, hierarchical, …
    livello: Mapped[int] = mapped_column(Integer, default=0, server_default="0")  # 0 = foglia
    percorso: Mapped[list[str]] = mapped_column(JSONB, default=list)
    content: Mapped[str] = mapped_column(Text)
    # la dimensione viene dalla configurazione: 384 con l'embedder locale, 1536 con OpenAI
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dim))
    chunk_metadata: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    # chi può leggerlo: ogni chunk eredita il livello del suo documento
    visibility: Mapped[str] = mapped_column(
        String(32), default="public", server_default="public", index=True
    )
    testo_ricerca: Mapped[str] = mapped_column(
        TSVECTOR, Computed("to_tsvector('italian', content)", persisted=True)
    )
