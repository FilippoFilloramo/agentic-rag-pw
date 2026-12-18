# tests/test_agente_rag.py — l'agentic RAG: il ruolo fuori dalla portata del modello, il replay
from decimal import Decimal
from pathlib import Path

from src.agents.rag_agente import (
    ArgomentiCerca,
    EsitoAgente,
    chiave_agente,
    rispondi_con_agente,
)
from src.config import settings
from src.llm.registro import Registratore
from src.llm.replay import ReplayProvider
from src.llm.types import LLMResponse
from src.observability.cost_tracker import Listino
from src.services.retrieval_service import RetrievalService
from tests.conftest import DOMANDA_RISERVATA
from tests.finti import EmbedderFinto, ModelloScriptato, risposta_con_strumento

FINALE = LLMResponse(content="Ecco la procedura [fixed:prova:00001].", model="finto")


def cerca(**argomenti: str) -> LLMResponse:
    return risposta_con_strumento("cerca", argomenti)


async def agente(s, llm, ruolo: str, budget: str = "1") -> EsitoAgente:
    return await rispondi_con_agente(
        DOMANDA_RISERVATA,
        ruolo,
        servizio=RetrievalService(s),
        embedder=EmbedderFinto(),
        llm=llm,
        soglia=-1.0,
        max_passi=4,
        budget_usd=Decimal(budget),
        listino=Listino.da(settings),
    )


def test_il_ruolo_non_e_fra_gli_argomenti_dello_strumento():
    assert set(ArgomentiCerca.model_json_schema()["properties"]) == {"domanda", "vista"}


async def test_il_modello_non_puo_passare_il_ruolo(indice_di_prova):
    """Il modello prova a cercare come admin: l'argomento in più è un errore di validazione,
    lo strumento non gira, e il modello riceve l'errore come osservazione."""
    tentativo = cerca(domanda=DOMANDA_RISERVATA, vista="fixed", ruolo="admin")
    esito = await agente(indice_di_prova, ModelloScriptato([tentativo, FINALE]), "operator")
    assert esito.ricerche == []
    assert esito.uscita == "model"


async def test_lo_strumento_cerca_con_il_ruolo_di_chi_chiede(indice_di_prova):
    """Lo stesso modello, le stesse decisioni: i chunk cambiano con il ruolo che passa chi
    invoca, preso dal token, perché il ruolo sta nella costruzione dello strumento."""
    decisioni = [cerca(domanda=DOMANDA_RISERVATA, vista="fixed"), FINALE]
    operatore = await agente(indice_di_prova, ModelloScriptato(list(decisioni)), "operator")
    compliance = await agente(indice_di_prova, ModelloScriptato(list(decisioni)), "compliance_lead")
    doc = [[p.document_id for p in r.chunks] for r in operatore.ricerche]
    assert doc == [["prova:art_1"]]
    assert "prova:art_2" in [p.document_id for p in compliance.ricerche[0].chunks]
    assert operatore.fonti == []  # il chunk citato non l'ha mai visto
    assert [p.chunk_id for p in compliance.fonti] == ["fixed:prova:00001"]


async def test_una_traiettoria_registrata_si_rigioca_uguale(indice_di_prova, tmp_path: Path):
    decisioni = [cerca(domanda=DOMANDA_RISERVATA, vista="fixed"), FINALE]
    registro = Registratore(ModelloScriptato(decisioni), lambda _: "agente_rag_v1")
    dal_vivo = await agente(indice_di_prova, registro, "compliance_lead")
    registro.salva(tmp_path / "traiettorie_agente.jsonl")
    chiave = chiave_agente(DOMANDA_RISERVATA)
    assert sorted(registro.righe) == [f"{chiave}:passo-1", f"{chiave}:passo-2"]

    class Spia(ReplayProvider):
        cambiati: list[bool] = []

        async def complete(self, messages, max_tokens=500, tools=None, *, chiave) -> LLMResponse:
            r = await super().complete(messages, max_tokens, tools, chiave=chiave)
            self.cambiati.append(r.contesto_cambiato)
            return r

    spia = Spia(tmp_path)
    rigiocato = await agente(indice_di_prova, spia, "compliance_lead")
    assert rigiocato.risposta == dal_vivo.risposta
    assert [r.domanda for r in rigiocato.ricerche] == [r.domanda for r in dal_vivo.ricerche]
    assert spia.cambiati == [False, False]  # gli stessi messaggi, passo per passo


async def test_il_budget_ferma_l_agente_anche_in_replay(indice_di_prova, tmp_path: Path):
    """In replay il contatore dà a ogni passo il suo costo a listino: il budget si ferma nello
    stesso punto in cui si fermerebbe dal vivo, non mai."""
    registro = Registratore(
        ModelloScriptato([cerca(domanda=DOMANDA_RISERVATA, vista="fixed"), FINALE]),
        lambda _: "agente_rag_v1",
    )
    await agente(indice_di_prova, registro, "operator")
    registro.salva(tmp_path / "traiettorie_agente.jsonl")
    esito = await agente(indice_di_prova, ReplayProvider(tmp_path), "operator", budget="0")
    assert esito.uscita == "budget"
    assert esito.ricerche == []
    assert esito.costo_usd > 0
