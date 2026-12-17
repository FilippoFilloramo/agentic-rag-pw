# tests/test_permessi.py — l'ACL, e il filtro dei permessi DENTRO la query di recupero
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visible_to
from src.services.retrieval_service import RetrievalService
from tests.conftest import DOMANDA_RISERVATA
from tests.finti import EmbedderFinto


def test_ogni_ruolo_vede_i_suoi_livelli():
    assert "compliance_only" in visible_to("compliance_lead")
    assert "compliance_only" not in visible_to("operator")
    assert visible_to("ruolo_inventato") == ["public"]  # sconosciuto: solo il pubblico


async def _cerca(s: AsyncSession, ruolo: str, k: int) -> list[str]:
    vettore = await EmbedderFinto().embed_one(DOMANDA_RISERVATA)
    risultati = await RetrievalService(s).search_for_user(
        vettore, ruolo, vista="fixed", top_k=k, soglia=-1.0
    )
    return [r.document_id or "" for r in risultati]


async def test_il_riservato_non_torna_a_chi_non_lo_vede(indice_di_prova):
    assert await _cerca(indice_di_prova, "operator", k=5) == ["prova:art_1"]


async def test_chi_lo_vede_lo_trova_per_primo(indice_di_prova):
    assert await _cerca(indice_di_prova, "compliance_lead", k=5) == ["prova:art_2", "prova:art_1"]


async def test_il_filtro_sta_nel_where_e_non_dopo(indice_di_prova):
    """Con k=1 il chunk più vicino è il riservato. Se il filtro venisse applicato DOPO la
    query, l'operatore riceverebbe zero chunk; nel WHERE, riceve il pubblico."""
    assert await _cerca(indice_di_prova, "operator", k=1) == ["prova:art_1"]


async def test_la_ricerca_guarda_una_vista_sola(indice_di_prova):
    vettore = await EmbedderFinto().embed_one(DOMANDA_RISERVATA)
    altra = await RetrievalService(indice_di_prova).search_for_user(
        vettore, "admin", vista="hierarchical", top_k=5, soglia=-1.0
    )
    assert altra == []
