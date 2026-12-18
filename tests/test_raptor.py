# tests/test_raptor.py — l'albero dei riassunti: i permessi ereditati, la memoria, il determinismo
import tracemalloc

import numpy as np
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visibilita_ereditata
from src.services.ingest_service import Chunk, IngestService, chunks_hierarchical
from src.services.rag_config import RAGConfig
from src.services.raptor import Nodo, chiave_riassunto, costruisci_albero, kmeans, riassumi
from src.services.retrieval_service import RetrievalService
from tests.conftest import DOMANDA_RISERVATA, PUBBLICO, RISERVATO, copia
from tests.finti import EmbedderFinto, ModelloFisso, vettore

# Il riassunto che il modello finto scrive: vicino alla domanda riservata per parole e per
# vettore, così che, senza il filtro, sarebbe il primo risultato per chiunque.
RIASSUNTO = "Procedura interna riservata della Compliance sui clienti segnalati per contante."


def test_un_riassunto_eredita_il_livello_piu_restrittivo_dei_figli():
    assert visibilita_ereditata(["public", "public"]) == "public"
    assert visibilita_ereditata(["public", "internal"]) == "internal"
    assert visibilita_ereditata(["public", "compliance_only"]) == "compliance_only"
    assert visibilita_ereditata(["internal", "risk_only"]) == "risk_only"
    # risk_only e compliance_only insieme li legge solo admin, e nessun livello è solo suo
    with pytest.raises(ValueError, match="nessun livello"):
        visibilita_ereditata(["risk_only", "compliance_only"])


def test_il_kmeans_e_deterministico_e_non_passa_da_un_intermedio_n_per_k_per_d():
    x = np.random.default_rng(0).standard_normal((2000, 1536))
    tracemalloc.start()
    etichette = kmeans(x, 100)
    _, picco = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert (etichette == kmeans(x, 100)).all()
    # 2000 × 100 × 1536 float64 sarebbero 2,4 GB; N × K è meno di 2 MB
    assert picco < 100 * 2**20


def test_la_chiave_del_riassunto_e_l_insieme_dei_membri():
    assert chiave_riassunto(["b", "a"]) == chiave_riassunto(["a", "b"])
    assert chiave_riassunto(["a"]) != chiave_riassunto(["a", "b"])


def nodi_delle_foglie(foglie: list[Chunk]) -> list[Nodo]:
    d = EmbedderFinto().dimensione
    return [Nodo(f.id, f.content, f.visibility, np.asarray(vettore(f.content, d))) for f in foglie]


@pytest.fixture
async def albero_di_prova(sessione: AsyncSession) -> tuple[AsyncSession, Chunk]:
    """Due foglie della hierarchical, una pubblica e una riservata, e il loro riassunto."""
    documenti = [copia(PUBBLICO), copia(RISERVATO)]
    sessione.add_all(documenti)
    await sessione.commit()
    foglie = chunks_hierarchical(documenti, 1000, 200)
    await IngestService(sessione, EmbedderFinto()).scrivi_vista("hierarchical", foglie)
    riassunto, _ = await riassumi(ModelloFisso(RIASSUNTO), "riassumi", nodi_delle_foglie(foglie), 1)
    await IngestService(sessione, EmbedderFinto()).scrivi_vista("raptor", [riassunto])
    return sessione, riassunto


@pytest.mark.parametrize("recupero", ["vettoriale", "lessicale", "ibrido"])
async def test_chi_non_vede_il_riservato_non_lo_vede_nemmeno_attraverso_un_riassunto(
    albero_di_prova, recupero
):
    s, riassunto = albero_di_prova
    assert riassunto.visibility == "compliance_only"
    assert riassunto.livello == 1 and riassunto.document_id is None
    cfg = RAGConfig(vista="hierarchical", recupero=recupero, riassunti=True)
    e = EmbedderFinto()
    operatore = await RetrievalService(s).recupera(
        cfg, DOMANDA_RISERVATA, "operator", embedder=e, soglia=-1.0
    )
    assert riassunto.id not in [r.chunk_id for r in operatore]
    assert not any("riservat" in r.content.lower() for r in operatore)
    compliance = await RetrievalService(s).recupera(
        cfg, DOMANDA_RISERVATA, "compliance_lead", embedder=e, soglia=-1.0
    )
    assert riassunto.id in [r.chunk_id for r in compliance]  # per chi lo può leggere, c'è


async def test_senza_l_interruttore_i_riassunti_non_entrano(albero_di_prova):
    s, riassunto = albero_di_prova
    cfg = RAGConfig(vista="hierarchical", recupero="lessicale")
    risultati = await RetrievalService(s).recupera(
        cfg, DOMANDA_RISERVATA, "compliance_lead", embedder=EmbedderFinto(), soglia=-1.0
    )
    assert riassunto.id not in [r.chunk_id for r in risultati]


async def test_l_albero_si_ricostruisce_uguale():
    rng = np.random.default_rng(1)
    foglie = [
        Nodo(f"hierarchical:x:{i:05d}", f"testo {i}", "public", rng.standard_normal(16))
        for i in range(90)
    ]
    llm = ModelloFisso("un riassunto")
    uno, _ = await costruisci_albero(foglie, llm, EmbedderFinto(), "riassumi")
    chiavi = list(llm.chiavi)
    due, _ = await costruisci_albero(list(reversed(foglie)), llm, EmbedderFinto(), "riassumi")
    assert [n.id for n in uno] == [n.id for n in due]
    assert llm.chiavi[len(chiavi) :] == chiavi  # le stesse chiavi, nello stesso ordine
    assert {n.livello for n in uno} == {1, 2}
    assert sum(len(n.metadata["membri"]) for n in uno if n.livello == 1) == 90
