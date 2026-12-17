# tests/test_modelli.py — il provider OpenAI e gli embedder, contro i finti HTTP e il modello vero
from decimal import Decimal

import httpx2
import pytest

from src.config import EMBEDDER_NOTI, Settings, settings
from src.exceptions import DimensioneErrataError, LLMProviderError, TettoSuperatoError
from src.llm import factory
from src.llm.embedding import FastEmbedEmbedder, OpenAIEmbedder
from src.llm.openai_provider import OpenAIProvider
from src.llm.types import Message, ToolSpec
from src.observability.cost_tracker import CostTracker, Listino
from tests.finti import Registro, chiamata, completion, gestore_embedding, openai_finto

LISTINO = Listino.da(settings)
DOMANDA = [Message(role="user", content="Che cosa dice l'articolo 106?")]


async def test_il_provider_manda_il_modello_della_configurazione_e_conta_il_costo():
    registro = Registro()

    def gestore(r: httpx2.Request) -> httpx2.Response:
        registro.annota(r)
        return completion("L'albo [fonte-1].", prompt=100, uscita=20)

    provider = OpenAIProvider(openai_finto(gestore), settings.llm_model, LISTINO)
    r = await provider.complete(DOMANDA, max_tokens=300, chiave="qualunque")
    assert r.content == "L'albo [fonte-1]."
    assert registro.richieste[0]["model"] == settings.llm_model
    assert registro.richieste[0]["max_completion_tokens"] == 300
    assert r.tokens_used == 120
    attesa = (100 * settings.prezzo_ingresso_usd_1m + 20 * settings.prezzo_uscita_usd_1m) / 10**6
    assert r.cost_usd == attesa


async def test_il_provider_traduce_gli_strumenti_e_le_richieste_di_strumento():
    registro = Registro()

    def gestore(r: httpx2.Request) -> httpx2.Response:
        registro.annota(r)
        return completion(None, tool_calls=[chiamata("c1", "cerca", {"domanda": "contante"})])

    provider = OpenAIProvider(openai_finto(gestore), settings.llm_model, LISTINO)
    strumento = ToolSpec(
        name="cerca", description="cerca nei decreti", parameters={"type": "object"}
    )
    r = await provider.complete(DOMANDA, tools=[strumento], chiave="agente:X:passo-1")
    assert registro.richieste[0]["tools"][0]["function"]["name"] == "cerca"
    assert r.tool_calls[0].name == "cerca"
    assert r.tool_calls[0].arguments == '{"domanda": "contante"}'


async def test_un_guasto_del_fornitore_diventa_un_errore_del_provider():
    provider = OpenAIProvider(
        openai_finto(lambda r: httpx2.Response(500, json={"error": {"message": "giù"}})),
        settings.llm_model,
        LISTINO,
    )
    with pytest.raises(LLMProviderError):
        await provider.complete(DOMANDA, chiave="k")


async def test_max_chiamate_ferma_prima_della_chiamata_che_sfora():
    registro = Registro()

    def gestore(r: httpx2.Request) -> httpx2.Response:
        registro.annota(r)
        return completion("ok")

    provider = OpenAIProvider(openai_finto(gestore), settings.llm_model, LISTINO, CostTracker(1))
    await provider.complete(DOMANDA, chiave="k1")
    with pytest.raises(TettoSuperatoError):
        await provider.complete(DOMANDA, chiave="k2")
    assert len(registro.richieste) == 1  # la seconda non è partita


def test_con_openai_base_url_il_client_parla_con_il_server_compatibile(monkeypatch):
    """Il kit senza chiave: un server locale compatibile, nessuna chiave vera."""
    monkeypatch.setattr(settings, "openai_base_url", "http://kit.locale:11434/v1")
    monkeypatch.setattr(settings, "openai_api_key", "")
    factory.client_openai.cache_clear()
    try:
        client = factory.client_openai()
        assert str(client.base_url).startswith("http://kit.locale:11434/v1")
        assert client.api_key == "non-serve"
    finally:
        factory.client_openai.cache_clear()


def configura(**campi: object) -> Settings:
    return Settings.model_validate(
        {"database_url": "postgresql+asyncpg://x/y", "jwt_secret": "s" * 32, **campi}
    )


def test_la_dimensione_dell_embedder_deve_tornare_con_il_modello():
    s = configura(embedder="openai", embedding_model="", embedding_dim=0)
    assert (s.embedding_model, s.embedding_dim) == EMBEDDER_NOTI["openai"]
    with pytest.raises(ValueError, match="EMBEDDING_DIM"):
        configura(embedder="openai", embedding_model="", embedding_dim=384)
    with pytest.raises(ValueError, match="EMBEDDER=locale"):
        configura(embedder="openai", embedding_model=EMBEDDER_NOTI["locale"][0])
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        configura(chunk_size=500, chunk_overlap=500)


async def test_l_embedder_locale_produce_vettori_della_dimensione_dichiarata():
    """Il modello vero: la prima volta lo scarica (circa 240 MB), poi è in cache."""
    embedder = FastEmbedEmbedder(
        settings.embedding_model, settings.embedding_dim, settings.fastembed_cache_path
    )
    vettori = await embedder.embed(["Art. 106. Albo degli intermediari finanziari", "contante"])
    assert len(vettori) == 2
    assert all(len(v) == settings.embedding_dim == 384 for v in vettori)
    # una dimensione dichiarata sbagliata non arriva al database
    sbagliato = FastEmbedEmbedder(settings.embedding_model, 1536, settings.fastembed_cache_path)
    sbagliato._motore = embedder._motore  # lo stesso modello già caricato
    with pytest.raises(DimensioneErrataError):
        await sbagliato.embed(["contante"])


async def test_l_embedder_openai_lavora_a_lotti_e_tiene_l_ordine(monkeypatch):
    registro = Registro()
    monkeypatch.setattr(OpenAIEmbedder, "LOTTO", 2)
    tracker = CostTracker(10)
    embedder = OpenAIEmbedder(
        openai_finto(gestore_embedding(1536, registro)),
        "text-embedding-3-small",
        1536,
        LISTINO,
        tracker,
    )
    testi = ["uno", "due", "tre", "quattro", "cinque"]
    vettori = await embedder.embed(testi)
    assert [len(r["input"]) for r in registro.richieste] == [2, 2, 1]
    assert len(vettori) == 5 and all(len(v) == 1536 for v in vettori)
    assert vettori[3] == (await embedder.embed(["quattro"]))[0]
    assert tracker.chiamate == 4 and tracker.speso_usd == LISTINO.embedding(40)


async def test_l_embedder_openai_rifiuta_una_dimensione_che_non_torna():
    embedder = OpenAIEmbedder(
        openai_finto(gestore_embedding(1536)), "text-embedding-3-small", 384, LISTINO
    )
    with pytest.raises(DimensioneErrataError):
        await embedder.embed(["contante"])


def test_il_listino_viene_dalla_configurazione():
    assert LISTINO.generazione(1_000_000, 0) == settings.prezzo_ingresso_usd_1m
    assert LISTINO.embedding(1_000_000) == settings.prezzo_embedding_usd_1m
    assert isinstance(LISTINO.uscita_1m, Decimal)
