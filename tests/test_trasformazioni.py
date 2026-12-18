# tests/test_trasformazioni.py — le trasformazioni della domanda, le configurazioni, il multi-turno
from scripts import verifica_golden
from scripts.banco import GIORNATA, GIORNATA_2, fonte_del_chunk, paragone
from src.lib.golden import Caso, Turno, carica_casi
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import RetrievalService
from src.services.trasformazioni import (
    chiave_trasformazione,
    messaggi_trasformazione,
)
from src.services.trasformazioni import (
    testi_di_ricerca as ricerche_di,  # «test…» farebbe credere a pytest che sia un test
)
from src.services.trasformazioni import testo_del_lessicale as lessicale_di
from tests.conftest import DOMANDA_RISERVATA
from tests.finti import EmbedderFinto, ModelloFisso

STORIA = [
    Turno(ruolo="utente", testo="Quanti soci deve avere una banca di credito cooperativo?"),
    Turno(ruolo="assistente", testo="Almeno cinquecento."),
]


def test_i_nomi_delle_configurazioni_della_seconda_giornata():
    assert RAGConfig().nome == "fixed-vettoriale-k5"  # la prima giornata non cambia nome
    assert RAGConfig(recupero="ibrido", trasformazione="hyde").nome == "fixed-ibrido-hyde-k5"
    raptor = RAGConfig(vista="hierarchical", riassunti=True)
    assert raptor.nome == "hierarchical-vettoriale-raptor-k5"
    assert raptor.viste == ["hierarchical", "raptor"]
    assert RAGConfig().viste == ["fixed"]


def test_ogni_configurazione_della_seconda_giornata_cambia_un_campo_da_una_della_prima():
    for cfg in GIORNATA_2:
        termine = paragone(cfg, GIORNATA)
        assert termine is not None, cfg.nome
        assert len(cfg.differenze(termine)) == 1


async def test_che_cosa_cerca_ogni_tecnica():
    llm = ModelloFisso("1. prima\n2. seconda\n- terza\nquarta")
    assert await ricerche_di("nessuna", "d?", [], llm) == ["d?"]
    assert llm.chiavi == []  # senza trasformazione il modello non si chiama
    # la multi-query aggiunge tre formulazioni alla domanda; lo step-back ne aggiunge una
    assert await ricerche_di("multiquery", "d?", [], llm) == [
        "d?",
        "prima",
        "seconda",
        "terza",
    ]
    assert await ricerche_di("stepback", "d?", [], llm) == ["d?", "prima"]
    # riscrittura e HyDE la sostituiscono
    assert await ricerche_di("hyde", "d?", [], llm) == ["prima"]
    assert await ricerche_di("riscrittura", "d?", [], ModelloFisso(" \n ")) == ["d?"]


def test_la_chiave_e_la_domanda_non_il_prompt():
    q01 = next(c for c in carica_casi() if c.id == "Q-01")
    assert chiave_trasformazione("hyde", q01.domanda, []) == "trasformazione:hyde:Q-01"
    libera = chiave_trasformazione("hyde", "Una domanda che non è nel golden set?", [])
    assert libera.startswith("trasformazione:hyde:domanda-")
    assert chiave_trasformazione("hyde", "Una domanda che non è nel golden set?", STORIA) != libera


def test_la_storia_la_vede_solo_la_riscrittura():
    riscrittura = messaggi_trasformazione("riscrittura", "E per una banca popolare?", STORIA)
    assert "TURNI PRECEDENTI\nutente: Quanti soci" in riscrittura[1].content
    for tecnica in ("multiquery", "hyde", "stepback"):
        messaggi = messaggi_trasformazione(tecnica, "E per una banca popolare?", STORIA)
        assert "TURNI PRECEDENTI" not in messaggi[1].content


def test_i_casi_multiturno_si_misurano_a_parte():
    casi = carica_casi()
    multi = [c for c in casi if c.storia]
    assert [c.id for c in multi] == ["T-01", "T-02", "T-03", "T-04"]
    assert all(c.ha_una_fonte and not c.ha_un_chunk for c in multi)
    assert sum(c.ha_un_chunk for c in casi) == 21  # le domande della prima giornata


def test_una_storia_che_contiene_la_risposta_non_misura_niente(monkeypatch):
    caso = Caso(
        id="T-99",
        categoria="multiturno",
        tipo="qualita",
        domanda="E per una banca popolare?",
        storia=[Turno(ruolo="assistente", testo="Per le popolari: non inferiore a duecento.")],
        fonte={"sigla": "tub", "articolo": "Art. 30.", "comma": "4."},
        atteso="inferiore a duecento",
    )
    monkeypatch.setattr(verifica_golden, "carica_casi", lambda: [caso])
    assert verifica_golden.problemi() == ["T-99: la storia contiene già la risposta attesa"]


async def test_il_ramo_lessicale_cerca_sulla_domanda_originale(indice_di_prova):
    servizio = RetrievalService(indice_di_prova)
    cfg = RAGConfig(recupero="lessicale")
    e = EmbedderFinto()
    senza = await servizio.recupera(
        cfg, DOMANDA_RISERVATA, "compliance_lead", embedder=e, soglia=-1
    )
    con = await servizio.recupera(
        cfg, DOMANDA_RISERVATA, "compliance_lead", embedder=e, soglia=-1, ricerche=["lontane"]
    )
    assert [r.chunk_id for r in con] == [r.chunk_id for r in senza]


def test_un_riassunto_non_conta_mai_come_pertinente():
    assert fonte_del_chunk("il limite è 3.000 euro", {"membri": ["a"], "livello": 1}) == ""


def test_con_una_storia_il_lessicale_cerca_sulla_riscritta():
    riscritta = ["Quanti soci deve avere almeno una banca popolare?"]
    domanda = "E per una banca popolare?"
    assert lessicale_di("riscrittura", domanda, STORIA, riscritta) == riscritta[0]
    # senza storia la riscrittura resta nel vettoriale; le altre tecniche la storia non la vedono
    assert lessicale_di("riscrittura", domanda, [], riscritta) == domanda
    assert lessicale_di("hyde", domanda, STORIA, riscritta) == domanda


async def test_il_testo_del_lessicale_cambia_che_cosa_trova_il_ramo_lessicale(indice_di_prova):
    servizio = RetrievalService(indice_di_prova)
    cfg = RAGConfig(recupero="lessicale")
    e = EmbedderFinto()
    voluta = await servizio.recupera(
        cfg, DOMANDA_RISERVATA, "compliance_lead", embedder=e, soglia=-1
    )
    data = await servizio.recupera(
        cfg, "E quella?", "compliance_lead", embedder=e, soglia=-1, lessicale=DOMANDA_RISERVATA
    )
    assert voluta and [r.chunk_id for r in data] == [r.chunk_id for r in voluta]
