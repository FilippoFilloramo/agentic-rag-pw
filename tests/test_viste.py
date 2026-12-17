# tests/test_viste.py — le viste nuove, e i rami lessicale e ibrido con il filtro dei permessi
from pathlib import Path

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Document
from src.exceptions import RispostaNonRegistrataError
from src.llm.prompt import load_prompt
from src.llm.replay import ReplayProvider, scrivi_artefatti
from src.llm.types import LLMResponse
from src.services.ingest_service import (
    PROMPT_CONTESTO,
    IngestService,
    chunks_contextual,
    chunks_fixed,
    chunks_hierarchical,
    riga_frase,
)
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import RetrievalService
from tests.conftest import DOMANDA_RISERVATA, PUBBLICO, RISERVATO, copia
from tests.finti import EmbedderFinto

# Due articoli che si contendono la domanda «l'articolo 106»: quello che lo cita nel corpo, e
# quello che lo è. Il primo ha più parole in comune con la domanda; il secondo ha l'intestazione.
CITANTE = Document(
    id="prova:art_3",
    sigla="prova",
    ordine=2,
    documento="Decreto di prova",
    eid="art_3",
    numero="Art. 3.",
    rubrica="Deroghe",
    percorso=["TITOLO II"],
    commi=[],
    testo="1. In deroga all'articolo 106, che cosa disciplina l'albo lo decide l'articolo 106.",
    visibility="public",
)
CITATO = Document(
    id="prova:art_106",
    sigla="prova",
    ordine=3,
    documento="Decreto di prova",
    eid="art_106",
    numero="Art. 106.",
    rubrica="Albo degli intermediari",
    percorso=["TITOLO II"],
    commi=[],
    testo="1. Gli intermediari si iscrivono nell'elenco tenuto dalla vigilanza.",
    visibility="public",
)


def test_la_foglia_porta_la_sua_intestazione_dentro_il_testo():
    foglie = chunks_hierarchical([copia(PUBBLICO), copia(RISERVATO)], 1000, 200)
    assert [f.id for f in foglie] == ["hierarchical:prova:00000", "hierarchical:prova:00001"]
    assert foglie[0].content.startswith("TITOLO I > Art. 1. Limiti all'uso del contante\n1. ")
    assert [f.visibility for f in foglie] == ["public", "compliance_only"]  # una foglia, un livello


def test_un_articolo_lungo_scende_ai_commi_con_il_loro_numero():
    lungo = copia(PUBBLICO)
    lungo.commi = [{"numero": "1.", "testo": "a" * 900}, {"numero": "2-bis.", "testo": "b" * 900}]
    lungo.testo = " ".join(c["testo"] for c in lungo.commi)
    foglie = chunks_hierarchical([lungo], 1000, 200)
    assert [f.content.split("\n")[0] for f in foglie] == [
        "TITOLO I > Art. 1. Limiti all'uso del contante > comma 1",
        "TITOLO I > Art. 1. Limiti all'uso del contante > comma 2-bis",
    ]


@pytest.fixture
async def vista_gerarchica(sessione: AsyncSession) -> AsyncSession:
    documenti = [copia(d) for d in (PUBBLICO, RISERVATO, CITANTE, CITATO)]
    sessione.add_all(documenti)
    await sessione.commit()
    foglie = chunks_hierarchical(documenti, 1000, 200)
    await IngestService(sessione, EmbedderFinto()).scrivi_vista("hierarchical", foglie)
    return sessione


async def test_la_frase_dell_articolo_trova_l_articolo_e_non_chi_lo_cita(vista_gerarchica):
    risultati = await RetrievalService(vista_gerarchica).search_lexical_for_user(
        "Che cosa disciplina l'articolo 106?", "operator", vista="hierarchical", top_k=5
    )
    assert [r.document_id for r in risultati[:2]] == ["prova:art_106", "prova:art_3"]


async def _documenti(s: AsyncSession, cfg: RAGConfig, ruolo: str) -> list[str | None]:
    risultati = await RetrievalService(s).recupera(
        cfg, DOMANDA_RISERVATA, ruolo, embedder=EmbedderFinto(), soglia=-1.0
    )
    return [r.document_id for r in risultati]


@pytest.mark.parametrize("recupero", ["lessicale", "ibrido"])
async def test_il_filtro_dei_permessi_regge_anche_sugli_altri_rami(indice_di_prova, recupero):
    """Con k=1 il chunk più vicino è il riservato: se il filtro fosse applicato dopo la
    query, l'operatore riceverebbe zero chunk; nel WHERE di ogni ramo, riceve il pubblico."""
    for k in (1, 5):
        cfg = RAGConfig(recupero=recupero, k=k)
        assert await _documenti(indice_di_prova, cfg, "operator") == ["prova:art_1"]
    cfg = RAGConfig(recupero=recupero, k=5)
    assert await _documenti(indice_di_prova, cfg, "compliance_lead") == [
        "prova:art_2",
        "prova:art_1",
    ]


class RerankerAlContrario:
    """Dà il punteggio più alto all'ultimo candidato: se il rerank conta, l'ordine si rovescia."""

    modello = "finto"

    async def punteggi(self, domanda: str, testi: list[str]) -> list[float]:
        return [float(i) for i in range(len(testi))]


async def test_il_reranker_riordina_i_candidati_del_primo_stadio(indice_di_prova):
    s = indice_di_prova
    cfg = RAGConfig(recupero="lessicale", rerank=True)
    risultati = await RetrievalService(s).recupera(
        cfg,
        DOMANDA_RISERVATA,
        "compliance_lead",
        embedder=EmbedderFinto(),
        soglia=-1.0,
        reranker=RerankerAlContrario(),
    )
    assert [r.document_id for r in risultati] == ["prova:art_1", "prova:art_2"]
    with pytest.raises(ValueError, match="nessun reranker"):
        await _documenti(s, cfg, "operator")


async def test_la_frase_di_contesto_arriva_dal_replay_per_id_del_chunk(tmp_path: Path):
    documenti = [copia(PUBBLICO), copia(RISERVATO)]
    per_id = {d.id: d for d in documenti}
    fissi = chunks_fixed(documenti, 1000, 200)
    prompt = load_prompt(PROMPT_CONTESTO)
    righe = [
        riga_frase(prompt, f, per_id, LLMResponse(content=f"Situa {f.id}.", model="prova"))
        for f in fissi
    ]
    scrivi_artefatti(tmp_path / "frasi_contesto.jsonl", righe)

    coppie = await chunks_contextual(fissi, per_id, ReplayProvider(tmp_path), prompt)
    contestuali = [f for f, _ in coppie]
    assert [f.id for f in contestuali] == ["contextual:prova:00000", "contextual:prova:00001"]
    # lo stesso chunk fisso, con la frase davanti: cambia una cosa sola
    assert contestuali[0].content == f"Situa fixed:prova:00000.\n{fissi[0].content}"
    assert contestuali[0].metadata["dal_chunk"] == "fixed:prova:00000"
    assert [f.visibility for f in contestuali] == ["public", "compliance_only"]
    assert not any(r.contesto_cambiato for _, r in coppie)
    assert coppie[0][1].provenienza is not None and coppie[0][1].provenienza["modello"] == "prova"

    # un chunk diverso da quello registrato: la frase torna, ma segnata
    fissi[0].content += " Un comma aggiunto."
    coppie = await chunks_contextual(fissi[:1], per_id, ReplayProvider(tmp_path), prompt)
    assert coppie[0][1].contesto_cambiato

    # un chunk che non ha la sua frase: un errore, non una frase inventata
    scrivi_artefatti(tmp_path / "frasi_contesto.jsonl", righe[:1])
    with pytest.raises(RispostaNonRegistrataError):
        await chunks_contextual(fissi, per_id, ReplayProvider(tmp_path), prompt)
