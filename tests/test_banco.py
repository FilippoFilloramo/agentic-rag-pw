# tests/test_banco.py — le metriche, la fusione, la frase dell'articolo, gli interruttori
import math

import pytest
from pydantic import ValidationError

from scripts.banco import GIORNATA, fonte_del_chunk, misura, paragone
from src.lib.golden import Caso
from src.lib.metriche import hit_at_k, ndcg_at_k, posizione, reciprocal_rank
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import RetrievalResult, fondi_rrf, frase_articolo, termini
from tests.conftest import DOMANDA_RISERVATA
from tests.finti import EmbedderFinto


def test_le_metriche_su_una_classifica_costruita_a_mano():
    giudizi = [False, True, False, True, False]  # pertinenti in seconda e quarta posizione
    assert posizione(giudizi) == 2
    assert hit_at_k(giudizi, 5) == 1.0
    assert hit_at_k(giudizi, 1) == 0.0  # con k=1 il chunk giusto non arriva
    assert reciprocal_rank(giudizi, 5) == 0.5
    ideale = 1 + 1 / math.log2(3)  # due pertinenti nella vista, tutti e due in cima
    assert ndcg_at_k(giudizi, 5, 2) == pytest.approx((1 / math.log2(3) + 1 / math.log2(5)) / ideale)


def test_nessun_pertinente_vale_zero_e_oltre_k_non_conta():
    assert ndcg_at_k([False] * 5, 5, 3) == 0.0
    assert reciprocal_rank([False] * 5 + [True], 5) == 0.0
    assert hit_at_k([False] * 5 + [True], 5) == 0.0


def test_ndcg_vede_quello_che_mrr_non_vede():
    """Due classifiche con il primo giusto: per MRR sono uguali; per nDCG no, se la risposta
    sta in tre chunk della vista e una classifica ne porta uno e l'altra tre."""
    uno, tre = [True, False, False, False, False], [True, True, True, False, False]
    assert reciprocal_rank(uno, 5) == reciprocal_rank(tre, 5) == 1.0
    assert ndcg_at_k(tre, 5, 3) == pytest.approx(1.0)
    assert ndcg_at_k(uno, 5, 3) < 0.5
    assert ndcg_at_k([True] * 5, 5, 10) == pytest.approx(1.0)  # l'ideale si ferma a k


def _r(chunk_id: str) -> RetrievalResult:
    return RetrievalResult(chunk_id=chunk_id, document_id=None, content="", similarity=0.0)


def test_rrf_somma_gli_inversi_delle_posizioni():
    fusi = fondi_rrf([[_r("a"), _r("b"), _r("c")], [_r("c"), _r("a"), _r("d")]])
    assert [r.chunk_id for r in fusi] == ["a", "c", "b", "d"]
    assert fusi[0].similarity == pytest.approx(1 / 61 + 1 / 62)
    # a parità di punteggio decide l'id, non l'ordine in cui sono arrivati i rami
    assert [r.chunk_id for r in fondi_rrf([[_r("y")], [_r("x")]])] == ["x", "y"]


def test_la_frase_dell_articolo_usa_la_forma_dell_intestazione():
    assert frase_articolo("Che cosa disciplina l'articolo 106 del TUB?") == '"art 106"'
    assert frase_articolo("E l'art. 114-novies?") == '"art 114-novies"'
    assert frase_articolo("Che cosa dice l'articolo 6 bis?") == '"art 6-bis"'
    assert frase_articolo("Chi controlla le finanziarie?") is None


def test_i_termini_sono_in_or_senza_le_parole_che_ogni_domanda_contiene():
    assert termini("Che cosa prevede l'articolo 117 sulla forma dei contratti?") == (
        "articolo or 117 or sulla or forma or contratti"
    )
    assert termini("Che cosa?") == ""


def test_una_configurazione_ha_un_campo_per_interruttore():
    partenza = RAGConfig()
    assert partenza.nome == "fixed-vettoriale-k5"
    assert RAGConfig(vista="hierarchical", rerank=True).differenze(partenza) == ["vista", "rerank"]
    with pytest.raises(ValidationError):
        RAGConfig(vista="inventata")
    with pytest.raises(ValidationError):
        RAGConfig(ruolo="admin")  # type: ignore[call-arg]  # il ruolo non è un interruttore


def test_ogni_configurazione_della_giornata_cambia_un_campo_solo():
    for i, cfg in enumerate(GIORNATA[1:], start=1):
        assert paragone(cfg, GIORNATA[:i]) is not None, cfg.nome


def test_la_pertinenza_si_giudica_sul_fonte_del_chunk_non_sulla_frase():
    assert (
        fonte_del_chunk("Frase con 3.000 euro\ntesto", {"frase": "Frase con 3.000 euro"})
        == "testo"
    )
    assert fonte_del_chunk("testo", {}) == "testo"


async def test_il_banco_misura_e_conta_solo_cio_che_il_ruolo_vede(indice_di_prova):
    caso = Caso(
        id="X-01",
        categoria="prova",
        tipo="qualita",
        domanda=DOMANDA_RISERVATA,
        fonte={"sigla": "prova", "articolo": "Art. 1."},
        atteso="trasferimento di contante",
    )
    cfg = RAGConfig(recupero="lessicale")
    esito = await misura(indice_di_prova, cfg, [caso], EmbedderFinto(), None)
    assert esito["metriche"] == {"hit_at_k": 1.0, "mrr": 1.0, "ndcg_at_k": 1.0}
    assert esito["per_famiglia"]["prova"]["domande"] == 1
    assert esito["ambiente"]["chunks_nella_vista"] == 1  # il riservato non si conta
    assert esito["per_domanda"][0]["chunks"] == ["fixed:prova:00000"]
    assert esito["per_domanda"][0]["latenza_ms"] >= 0
