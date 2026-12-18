# tests/test_estensione.py — la regola che salta la trasformazione quando non serve
from src.config import settings
from src.lib.golden import Turno
from src.llm.prompt import load_prompt
from src.services.rag_config import RAGConfig
from src.services.rag_service import PROMPT_SISTEMA, RAGService
from src.services.retrieval_service import RetrievalService
from src.services.trasformazioni import domanda_gia_normativa, serve_trasformazione
from tests.finti import EmbedderFinto, ModelloFisso


def test_la_configurazione_condizionale_cambia_un_campo_solo():
    base = RAGConfig(recupero="ibrido", trasformazione="hyde")
    cond = RAGConfig(recupero="ibrido", trasformazione="hyde", trasformazione_condizionale=True)
    assert cond.differenze(base) == ["trasformazione_condizionale"]
    assert cond.nome == "fixed-ibrido-hyde-condizionale-k5"
    assert base.nome == "fixed-ibrido-hyde-k5"  # il nome della riga di paragone non cambia


def test_la_regola_salta_solo_le_domande_gia_normative():
    assert domanda_gia_normativa("Che cosa disciplina l'articolo 106 del Testo Unico Bancario?")
    assert domanda_gia_normativa("Quali sono i requisiti di autorizzazione della banca?")
    assert not domanda_gia_normativa("Come funziona il conto di un amico?")
    storia = [Turno(ruolo="utente", testo="Quanti soci deve avere una banca?")]
    assert serve_trasformazione("riscrittura", "E per una banca popolare?", storia, True)
    assert not serve_trasformazione("nessuna", "Qualsiasi domanda?", [], True)


class RetrievalSpia(RetrievalService):
    def __init__(self) -> None:
        self.vista_domanda: list[str] = []
        self.ricerche_ricevute: list[list[str] | None] = []

    async def recupera(
        self, cfg, domanda, role, *, embedder=None, soglia=0.0, reranker=None,
        ricerche=None, lessicale=None,
    ):
        self.vista_domanda.append(domanda)
        self.ricerche_ricevute.append(ricerche)
        return []


def _servizio(llm: ModelloFisso, retrieval: RetrievalSpia) -> RAGService:
    return RAGService(
        retrieval,
        EmbedderFinto(),
        llm,
        load_prompt(PROMPT_SISTEMA),
        config=RAGConfig(
            recupero="lessicale",
            trasformazione="hyde",
            trasformazione_condizionale=True,
        ),
        soglia=settings.soglia_similarita,
    )


async def test_se_la_regola_dice_no_il_modello_della_trasformazione_non_si_chiama():
    llm = ModelloFisso("non dovrebbe essere chiamato")
    retrieval = RetrievalSpia()
    service = _servizio(llm, retrieval)
    await service.recupera(
        "Che cosa dice l'articolo 1 sulla procedura interna riservata?", "operator"
    )
    assert llm.chiavi == []
    assert retrieval.ricerche_ricevute == [None]
    assert retrieval.vista_domanda[0].startswith("Che cosa dice l'articolo 1")


async def test_se_la_regola_dice_si_il_modello_della_trasformazione_si_chiama():
    llm = ModelloFisso("passaggio ipotetico")
    retrieval = RetrievalSpia()
    service = _servizio(llm, retrieval)
    await service.recupera("Come funziona il conto di un amico?", "operator")
    assert len(llm.chiavi) == 1
    assert retrieval.ricerche_ricevute == [["passaggio ipotetico"]]
