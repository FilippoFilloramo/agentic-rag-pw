"""lo schema intero: documents e document_chunks

Revision ID: 0001_schema
Revises:
Create Date: 2026-11-26

Una migrazione sola, con tutte le colonne che il corso userà. La dimensione del vettore
non è scritta qui: viene da EMBEDDING_DIM, quindi la stessa migrazione crea i vettori da
384 nel database dell'embedder locale e da 1536 in quello di OpenAI.
"""
from typing import Sequence, Union

import pgvector.sqlalchemy
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

from src.config import settings

revision: str = '0001_schema'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")  # prima di ogni colonna Vector
    op.create_table('documents',
    sa.Column('id', sa.String(length=80), nullable=False),
    sa.Column('sigla', sa.String(length=32), nullable=False),
    sa.Column('ordine', sa.Integer(), nullable=False),
    sa.Column('documento', sa.String(length=200), nullable=False),
    sa.Column('eid', sa.String(length=64), nullable=False),
    sa.Column('numero', sa.String(length=32), nullable=False),
    sa.Column('rubrica', sa.Text(), nullable=False),
    sa.Column('percorso', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('commi', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('testo', sa.Text(), nullable=False),
    sa.Column('visibility', sa.String(length=32), server_default='public', nullable=False),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_documents_sigla'), 'documents', ['sigla'], unique=False)
    op.create_table('document_chunks',
    sa.Column('id', sa.String(length=120), nullable=False),
    sa.Column('document_id', sa.String(length=80), nullable=True),
    sa.Column('chunk_index', sa.Integer(), nullable=False),
    sa.Column('vista', sa.String(length=32), nullable=False),
    sa.Column('livello', sa.Integer(), server_default='0', nullable=False),
    sa.Column('percorso', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('content', sa.Text(), nullable=False),
    sa.Column('embedding', pgvector.sqlalchemy.vector.VECTOR(dim=settings.embedding_dim), nullable=False),
    sa.Column('chunk_metadata', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('visibility', sa.String(length=32), server_default='public', nullable=False),
    sa.Column('testo_ricerca', postgresql.TSVECTOR(), sa.Computed("to_tsvector('italian', content)", persisted=True), nullable=False),
    sa.ForeignKeyConstraint(['document_id'], ['documents.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_document_chunks_document_id'), 'document_chunks', ['document_id'], unique=False)
    op.create_index(op.f('ix_document_chunks_vista'), 'document_chunks', ['vista'], unique=False)
    op.create_index(op.f('ix_document_chunks_visibility'), 'document_chunks', ['visibility'], unique=False)
    op.create_index('ix_document_chunks_testo_ricerca', 'document_chunks', ['testo_ricerca'], unique=False, postgresql_using='gin')
    op.create_index('ix_document_chunks_vista_document', 'document_chunks', ['vista', 'document_id'], unique=False)


def downgrade() -> None:
    op.drop_index('ix_document_chunks_vista_document', table_name='document_chunks')
    op.drop_index('ix_document_chunks_testo_ricerca', table_name='document_chunks', postgresql_using='gin')
    op.drop_index(op.f('ix_document_chunks_visibility'), table_name='document_chunks')
    op.drop_index(op.f('ix_document_chunks_vista'), table_name='document_chunks')
    op.drop_index(op.f('ix_document_chunks_document_id'), table_name='document_chunks')
    op.drop_table('document_chunks')
    op.drop_index(op.f('ix_documents_sigla'), table_name='documents')
    op.drop_table('documents')
