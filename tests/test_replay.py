# tests/test_replay.py — il modello come dato: per chiave stabile, mai per testo del prompt
from datetime import date
from pathlib import Path

import pytest

from src.api.domanda import CONFIGURAZIONI
from src.exceptions import RispostaNonRegistrataError
from src.lib.golden import carica_casi
from src.llm.replay import (
    Provenienza,
    ReplayProvider,
    RigaArtefatto,
    RispostaRegistrata,
    leggi_artefatti,
    scrivi_artefatti,
)
from src.llm.types import Message, impronta_messaggi
from src.services.rag_service import PROMPT_SISTEMA, chiave_risposta

MESSAGGI = [Message(role="system", content="regole"), Message(role="user", content="domanda")]


def riga(chiave: str, testo: str, messaggi: list[Message] = MESSAGGI) -> RigaArtefatto:
    return RigaArtefatto(
        chiave=chiave,
        risposta=RispostaRegistrata(content=testo),
        provenienza=Provenienza(
            modello="modello-di-prova",
            data=date(2026, 11, 26),
            prompt="rag_sistema_v1",
            impronta_prompt=impronta_messaggi(messaggi),
            messaggi=messaggi,
        ),
    )


async def test_la_chiave_trovata_restituisce_la_risposta_registrata(tmp_path: Path):
    scrivi_artefatti(tmp_path / "a.jsonl", [riga("risposta_base:L-01", "registrata")])
    r = await ReplayProvider(tmp_path).complete(MESSAGGI, chiave="risposta_base:L-01")
    assert r.content == "registrata"
    assert r.cost_usd == 0
    assert r.provenienza == {
        "modello": "modello-di-prova",
        "data": "2026-11-26",
        "prompt": "rag_sistema_v1",
    }
    assert r.contesto_cambiato is False


async def test_la_chiave_mancante_alza_un_errore_che_dice_cosa_fare(tmp_path: Path):
    scrivi_artefatti(tmp_path / "a.jsonl", [riga("risposta_base:L-01", "registrata")])
    with pytest.raises(RispostaNonRegistrataError) as e:
        await ReplayProvider(tmp_path).complete(MESSAGGI, chiave="risposta_base:L-02")
    assert "risposta non registrata" in e.value.message
    assert "configura un modello" in e.value.message


async def test_un_prompt_cambiato_non_fa_mancare_la_risposta_ma_lo_dice(tmp_path: Path):
    scrivi_artefatti(tmp_path / "a.jsonl", [riga("k", "registrata")])
    altri = [Message(role="system", content="regole cambiate"), MESSAGGI[1]]
    r = await ReplayProvider(tmp_path).complete(altri, chiave="k")
    assert r.content == "registrata"
    assert r.contesto_cambiato is True


def test_una_chiave_ripetuta_e_un_errore_di_chi_ha_generato(tmp_path: Path):
    scrivi_artefatti(tmp_path / "a.jsonl", [riga("k", "uno")])
    scrivi_artefatti(tmp_path / "b.jsonl", [riga("k", "due")])
    with pytest.raises(ValueError, match="già registrata"):
        leggi_artefatti(tmp_path)


def test_la_chiave_della_risposta_e_l_id_della_domanda():
    caso = carica_casi()[0]
    assert chiave_risposta(caso.domanda) == f"risposta_base:{caso.id}"
    # maiuscole, spazi e punto interrogativo non la cambiano
    assert (
        chiave_risposta("  " + caso.domanda.upper().rstrip("?") + " ") == f"risposta_base:{caso.id}"
    )
    assert chiave_risposta("una domanda che non è nel golden set").startswith(
        "risposta_base:domanda-"
    )


def test_gli_artefatti_del_progetto_coprono_tutto_il_golden_set():
    """Il flusso offline regge su ogni domanda di prova: una risposta registrata per ciascuna,
    con la provenienza scritta."""
    artefatti = leggi_artefatti(Path("data/generati"))
    migliore = CONFIGURAZIONI["migliore"]
    for caso in (c for c in carica_casi() if not c.storia):  # le multi-turno non vanno da sole
        riga_ = artefatti[chiave_risposta(caso.domanda)]
        assert riga_.provenienza.modello and riga_.provenienza.messaggi
        # e la modalità migliore di POST /domanda: senza, in replay sarebbe un 503
        assert chiave_risposta(caso.domanda, migliore, PROMPT_SISTEMA) in artefatti, caso.id
