# tests/test_domanda.py — l'endpoint: il token, il ruolo che ne viene, le fonti, il replay
from datetime import date, timedelta
from pathlib import Path

from src.auth.tokens import create_access_token
from src.llm.factory import get_embedder, get_llm_provider
from src.llm.prompt import load_prompt
from src.llm.replay import (
    Provenienza,
    ReplayProvider,
    RigaArtefatto,
    RispostaRegistrata,
    scrivi_artefatti,
)
from src.llm.types import LLMResponse, impronta_messaggi
from src.main import app
from src.services.rag_service import PROMPT_SISTEMA, chiave_risposta, messaggi_rag
from src.services.retrieval_service import RetrievalService
from tests.conftest import DOMANDA_RISERVATA
from tests.finti import EmbedderFinto, ModelloFisso, ModelloScriptato, risposta_con_strumento


def intestazione(utente: str, ruolo: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(utente, ruolo)}"}


def con_modello(modello: object) -> None:
    app.dependency_overrides[get_embedder] = EmbedderFinto
    app.dependency_overrides[get_llm_provider] = lambda: modello


async def test_health_risponde_senza_token(client):
    r = await client.get("/health")
    assert r.status_code == 200
    assert r.json()["modelli"]["llm_provider"] == "replay"
    # il charset dichiarato: senza, PowerShell 5.1 legge gli accenti come ISO-8859-1
    assert r.headers["content-type"] == "application/json; charset=utf-8"


async def test_senza_token_e_401(client):
    r = await client.post("/domanda", json={"domanda": DOMANDA_RISERVATA})
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"
    assert r.json()["error"] == "UNAUTHORIZED"


async def test_un_token_falso_o_scaduto_e_401(client):
    falso = {"Authorization": "Bearer non.un.token"}
    assert (
        await client.post("/domanda", json={"domanda": "domanda"}, headers=falso)
    ).status_code == 401
    scaduto = create_access_token("mbianchi", "operator", ttl=timedelta(minutes=-1))
    r = await client.post(
        "/domanda", json={"domanda": "domanda"}, headers={"Authorization": f"Bearer {scaduto}"}
    )
    assert r.status_code == 401
    assert r.json()["message"] == "Token scaduto"


async def test_il_ruolo_nel_corpo_e_rifiutato(client, indice_di_prova):
    con_modello(ModelloFisso("Risposta [fonte-1]."))
    r = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA, "ruolo": "compliance_lead"},
        headers=intestazione("mbianchi", "operator"),
    )
    assert r.status_code == 422


async def test_il_ruolo_viene_dal_token(client, indice_di_prova):
    """La stessa domanda, due token: le fonti cambiano con il ruolo del token."""
    con_modello(ModelloFisso("Secondo la norma [fonte-1]."))
    operatore = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA},
        headers=intestazione("mbianchi", "operator"),
    )
    compliance = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA},
        headers=intestazione("grossi", "compliance_lead"),
    )
    assert operatore.status_code == compliance.status_code == 200
    assert operatore.json()["fonti"][0]["document_id"] == "prova:art_1"
    assert compliance.json()["fonti"][0]["document_id"] == "prova:art_2"
    assert operatore.json()["configurazione"]["ruolo"] == "operator"
    assert compliance.json()["configurazione"]["vista"] == "fixed"


async def test_il_rifiuto_del_modello_non_porta_fonti(client, indice_di_prova):
    con_modello(ModelloFisso("Non ho trovato informazioni sufficienti nei documenti disponibili."))
    r = await client.post(
        "/domanda", json={"domanda": DOMANDA_RISERVATA}, headers=intestazione("grossi", "admin")
    )
    assert r.json()["astenuta"] is True
    assert r.json()["fonti"] == []


async def test_in_replay_una_risposta_non_registrata_e_un_errore_chiaro(
    client, indice_di_prova, tmp_path: Path
):
    con_modello(ReplayProvider(tmp_path))  # nessun artefatto
    r = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA},
        headers=intestazione("mbianchi", "operator"),
    )
    assert r.status_code == 503
    assert r.json()["error"] == "RISPOSTA_NON_REGISTRATA"
    assert "configura un modello" in r.json()["message"]


async def test_in_replay_la_risposta_registrata_torna_con_la_sua_provenienza(
    client, indice_di_prova, tmp_path: Path
):
    # la risposta registrata con gli stessi messaggi che il servizio costruirà
    vettore = await EmbedderFinto().embed_one(DOMANDA_RISERVATA)
    chunks = await RetrievalService(indice_di_prova).search_for_user(
        vettore, "operator", vista="fixed", top_k=5, soglia=0.25
    )
    messaggi = messaggi_rag(load_prompt(PROMPT_SISTEMA), DOMANDA_RISERVATA, chunks)
    scrivi_artefatti(
        tmp_path / "risposte_base.jsonl",
        [
            RigaArtefatto(
                chiave=chiave_risposta(DOMANDA_RISERVATA),
                risposta=RispostaRegistrata(
                    content="Il contante oltre soglia è vietato [fonte-1]."
                ),
                provenienza=Provenienza(
                    modello="modello-di-prova",
                    data=date(2026, 11, 26),
                    prompt=PROMPT_SISTEMA,
                    impronta_prompt=impronta_messaggi(messaggi),
                    messaggi=messaggi,
                ),
            )
        ],
    )
    con_modello(ReplayProvider(tmp_path))
    r = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA},
        headers=intestazione("mbianchi", "operator"),
    )
    corpo = r.json()
    assert r.status_code == 200
    assert corpo["fonti"][0]["document_id"] == "prova:art_1"
    assert corpo["costo_usd"] == 0
    assert corpo["registrazione"] == {
        "modello": "modello-di-prova",
        "data": "2026-11-26",
        "prompt": PROMPT_SISTEMA,
        "contesto_cambiato": False,
    }
    # per un altro ruolo il contesto recuperato è diverso: la risposta torna, ma segnata
    r = await client.post(
        "/domanda", json={"domanda": DOMANDA_RISERVATA}, headers=intestazione("grossi", "admin")
    )
    assert r.json()["registrazione"]["contesto_cambiato"] is True


async def test_la_configurazione_migliore_si_chiede_per_nome_e_il_ruolo_no(client, indice_di_prova):
    con_modello(ModelloFisso("Secondo la norma [fonte-1]."))
    r = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA, "modalita": "migliore"},
        headers=intestazione("mbianchi", "operator"),
    )
    configurazione = r.json()["configurazione"]
    assert (configurazione["modalita"], configurazione["vista"]) == ("migliore", "contextual")
    assert configurazione["ricerca"] == "lessicale"
    # la vista contestuale di prova è vuota: niente chunk, il modello non si chiama
    assert r.json()["astenuta"] is True
    sbagliata = await client.post(
        "/domanda",
        json={"domanda": DOMANDA_RISERVATA, "modalita": "agente", "ruolo": "admin"},
        headers=intestazione("mbianchi", "operator"),
    )
    assert sbagliata.status_code == 422


async def test_l_agente_cerca_con_il_ruolo_del_token(client, indice_di_prova):
    """Lo stesso modello che chiede la stessa ricerca, due token: le fonti seguono il token."""

    def copione() -> ModelloScriptato:
        return ModelloScriptato(
            [
                risposta_con_strumento("cerca", {"domanda": DOMANDA_RISERVATA, "vista": "fixed"}),
                LLMResponse(content="La procedura [fixed:prova:00001].", model="finto"),
            ]
        )

    esiti = {}
    for utente, ruolo in (("mbianchi", "operator"), ("grossi", "compliance_lead")):
        con_modello(copione())
        r = await client.post(
            "/domanda",
            json={"domanda": DOMANDA_RISERVATA, "modalita": "agente"},
            headers=intestazione(utente, ruolo),
        )
        assert r.status_code == 200
        esiti[ruolo] = r.json()
    assert esiti["operator"]["fonti"] == []
    assert esiti["compliance_lead"]["fonti"][0]["chunk_id"] == "fixed:prova:00001"
    configurazione = esiti["operator"]["configurazione"]
    assert (configurazione["modalita"], configurazione["passi"]) == ("agente", 2)
    assert configurazione["uscita"] == "model"
    assert configurazione["ricerche"] == [{"domanda": DOMANDA_RISERVATA, "vista": "fixed"}]
