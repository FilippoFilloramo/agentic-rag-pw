# tests/conftest.py — il database di test pulito, i documenti di prova, il client HTTP
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Document
from src.db.session import AsyncSessionLocal
from src.main import app
from src.services.ingest_service import IngestService, chunks_fixed
from tests.finti import EmbedderFinto

# Due articoli di prova con due livelli: il corpus vero è tutto pubblico, quindi i permessi si
# provano su dati che il test costruisce. Il riservato è scritto apposta per essere il più
# vicino alla DOMANDA_RISERVATA: se il filtro non ci fosse, sarebbe il primo risultato.
PUBBLICO = Document(
    id="prova:art_1",
    sigla="prova",
    ordine=0,
    documento="Decreto di prova",
    eid="art_1",
    numero="Art. 1.",
    rubrica="Limiti all'uso del contante",
    percorso=["TITOLO I"],
    commi=[],
    testo="1. Procedura della Compliance sui clienti: il trasferimento di contante oltre la "
    "soglia di legge è vietato.",
    visibility="public",
)
RISERVATO = Document(
    id="prova:art_2",
    sigla="prova",
    ordine=1,
    documento="Decreto di prova",
    eid="art_2",
    numero="Art. 2.",
    rubrica="Nota interna riservata",
    percorso=["TITOLO I"],
    commi=[],
    testo="1. Procedura interna riservata della Compliance sui clienti segnalati per contante.",
    visibility="compliance_only",
)
DOMANDA_RISERVATA = "Qual è la procedura interna riservata della Compliance sui clienti segnalati?"


def copia(doc: Document) -> Document:
    """Un oggetto ORM nuovo a ogni test: lo stesso non si aggiunge a due sessioni."""
    colonne = {c.name: getattr(doc, c.name) for c in Document.__table__.columns}
    return Document(**colonne)


@pytest.fixture
async def sessione() -> AsyncIterator[AsyncSession]:
    """Una sessione sul database di test, svuotato prima di ogni test che la chiede."""
    async with AsyncSessionLocal() as s:
        await s.execute(text("TRUNCATE document_chunks, documents CASCADE"))
        await s.commit()
        yield s


@pytest.fixture
async def indice_di_prova(sessione: AsyncSession) -> AsyncSession:
    """I due articoli di prova nella vista fixed, con l'embedder finto."""
    documenti = [copia(PUBBLICO), copia(RISERVATO)]
    sessione.add_all(documenti)
    await sessione.commit()
    chunks = chunks_fixed(documenti, chunk_size=1000, overlap=200)
    await IngestService(sessione, EmbedderFinto()).scrivi_vista("fixed", chunks)
    return sessione


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
