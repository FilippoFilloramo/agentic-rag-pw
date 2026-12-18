# tests/test_comandi.py — i comandi: --stima non chiama niente, MAX_CHIAMATE ferma prima
import math

import httpx2
import pytest

from scripts import (
    agente,
    autocorrezione,
    banco,
    controlla_modello,
    costruisci_indice,
    emetti_token,
    genera_risposte,
    trasforma,
)
from src.auth.tokens import decode_token
from src.config import settings
from src.lib.golden import carica_casi
from src.llm.embedding import OpenAIEmbedder
from src.services.ingest_service import IngestService, chunks_hierarchical
from tests.conftest import PUBBLICO, RISERVATO, copia
from tests.finti import EmbedderFinto, openai_finto


def vietato(*_args: object, **_kwargs: object) -> object:
    raise AssertionError("--stima non deve costruire né chiamare nessun modello")


@pytest.fixture
def flusso_openai(monkeypatch):
    """La configurazione con la chiave, senza la chiave: ogni modello vero è vietato."""
    monkeypatch.setattr(settings, "embedder", "openai")
    monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-small")
    monkeypatch.setattr(settings, "embedding_dim", 1536)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    for modulo in (costruisci_indice, genera_risposte, banco, trasforma, autocorrezione, agente):
        for nome in ("embedder_per_comando", "provider_per_comando"):
            if hasattr(modulo, nome):
                monkeypatch.setattr(modulo, nome, vietato)


async def test_stima_dell_indice_conta_le_chiamate_senza_farle(
    indice_di_prova, flusso_openai, capsys
):
    esito = await costruisci_indice.main(["--viste", "fixed", "--stima"])
    uscita = capsys.readouterr().out
    assert esito == 0
    assert "vista fixed: 2 chunk" in uscita
    assert f"{math.ceil(2 / OpenAIEmbedder.LOTTO)} chiamate al modello" in uscita
    assert "USD" in uscita


async def test_stima_delle_risposte_conta_le_chiamate_senza_farle(flusso_openai, capsys):
    esito = await genera_risposte.main(["--stima"])
    uscita = capsys.readouterr().out
    casi = len([c for c in carica_casi() if not c.storia])
    attese = casi + math.ceil(casi / OpenAIEmbedder.LOTTO)  # risposte, più le domande vettorizzate
    assert esito == 0
    assert f"{attese} chiamate al modello" in uscita


async def test_max_chiamate_ferma_il_comando_prima_della_prima_chiamata(
    flusso_openai, monkeypatch, capsys
):
    monkeypatch.setattr(settings, "max_chiamate", 3)
    esito = await genera_risposte.main([])
    assert esito == 1
    assert "MAX_CHIAMATE" in capsys.readouterr().out


async def test_la_vista_raptor_chiede_prima_la_hierarchical(indice_di_prova, capsys):
    assert await costruisci_indice.main(["--viste", "raptor"]) == 1
    assert "prima --viste hierarchical" in capsys.readouterr().out
    assert await costruisci_indice.main(["--viste", "inventata"]) == 2


async def test_stima_della_vista_raptor_conta_riassunti_ed_embedding(sessione, capsys, monkeypatch):
    documenti = [copia(PUBBLICO), copia(RISERVATO)]
    sessione.add_all(documenti)
    await sessione.commit()
    foglie = chunks_hierarchical(documenti, 1000, 200)
    await IngestService(sessione, EmbedderFinto()).scrivi_vista("hierarchical", foglie)
    monkeypatch.setattr(settings, "llm_provider", "openai")
    monkeypatch.setattr(costruisci_indice, "provider_per_comando", vietato)
    assert await costruisci_indice.main(["--viste", "raptor", "--stima"]) == 0
    # due foglie: due grappoli al primo livello e due al secondo, quattro riassunti
    assert "4 chiamate al modello" in capsys.readouterr().out


async def test_stima_delle_trasformazioni_conta_le_chiamate_senza_farle(flusso_openai, capsys):
    assert await trasforma.main(["--stima"]) == 0
    casi = sum(c.ha_una_fonte for c in carica_casi())
    assert f"{casi * 4} chiamate al modello" in capsys.readouterr().out


async def test_le_trasformazioni_registrate_ci_sono_tutte(capsys):
    assert await trasforma.main([]) == 0
    assert "mancanti: 0" in capsys.readouterr().out


async def test_stima_del_banco_con_l_embedder_di_openai(flusso_openai, capsys):
    """Il banco non chiama modelli che generano, ma con l'embedder di OpenAI vettorizza a
    pagamento: il riscaldamento più una chiamata per domanda."""
    assert await banco.main(["--stima"]) == 0
    assert f"{1 + 21} chiamate al modello" in capsys.readouterr().out


async def test_max_chiamate_ferma_il_banco_prima_della_prima_chiamata(
    flusso_openai, monkeypatch, capsys
):
    monkeypatch.setattr(settings, "max_chiamate", 3)
    assert await banco.main([]) == 1
    assert "MAX_CHIAMATE è 3" in capsys.readouterr().out


async def test_stima_dell_autocorrezione_e_dell_agente_senza_chiamate(flusso_openai, capsys):
    assert await autocorrezione.main(["--stima"]) == 0
    assert await agente.main(["--stima"]) == 0
    uscita = capsys.readouterr().out
    assert f"{25 * autocorrezione.CHIAMATE_PER_ECCESSO + 25} chiamate al modello" in uscita
    assert f"{30 * settings.agente_max_passi} chiamate al modello" in uscita


async def test_stima_della_vista_contestuale_conta_le_frasi_senza_chiederle(
    indice_di_prova, flusso_openai, capsys
):
    """Una frase per chunk, più l'embedding: il conto prima di lanciare, nessuna chiamata."""
    esito = await costruisci_indice.main(["--viste", "contextual", "--stima", "--campione", "1"])
    uscita = capsys.readouterr().out
    assert esito == 0
    assert "vista contextual: 1 chunk" in uscita
    assert f"{1 + math.ceil(1 / OpenAIEmbedder.LOTTO)} chiamate al modello" in uscita


async def test_max_chiamate_ferma_la_vista_contestuale_prima_della_prima_frase(
    indice_di_prova, flusso_openai, monkeypatch, capsys
):
    monkeypatch.setattr(settings, "max_chiamate", 2)  # servono 2 frasi e 1 lotto di embedding
    assert await costruisci_indice.main(["--viste", "contextual"]) == 1
    assert "MAX_CHIAMATE è 2" in capsys.readouterr().out


async def test_la_stima_locale_non_ha_chiamate(indice_di_prova, capsys):
    assert await costruisci_indice.main(["--viste", "fixed", "--stima"]) == 0
    assert "0 chiamate al modello" in capsys.readouterr().out


def test_i_token_di_prova_portano_utente_e_ruolo(capsys):
    assert emetti_token.main(["--utente", "grossi"]) == 0
    token = capsys.readouterr().out.strip()
    assert decode_token(token)["role"] == "compliance_lead"


async def test_controlla_modello_segnala_una_data_di_spegnimento():
    def gestore(r: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "data": [
                    {
                        "id": "vecchio",
                        "object": "model",
                        "created": 0,
                        "owned_by": "x",
                        "shutdown_date": "2027-01-14",
                    },
                    {"id": "nuovo", "object": "model", "created": 0, "owned_by": "x"},
                ],
            },
        )

    problemi = await controlla_modello.controlla(
        openai_finto(gestore), ["vecchio", "nuovo", "sparito"]
    )
    assert problemi == [
        "vecchio: si spegne il 2027-01-14. Aggiorna LLM_MODEL e i prezzi",
        "sparito: non è fra i modelli disponibili con questa chiave",
    ]


async def test_controlla_modello_senza_chiave_esce_pulito(monkeypatch, capsys):
    monkeypatch.setattr(settings, "openai_api_key", "")
    assert await controlla_modello.main([]) == 0
    assert "nessuna chiave" in capsys.readouterr().out
