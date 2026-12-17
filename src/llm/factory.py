# src/llm/factory.py — un solo posto decide quale modello, quale embedder, e con quali client
from functools import cache
from pathlib import Path

from openai import AsyncOpenAI

from src.config import settings
from src.exceptions import AppError
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder, FastEmbedEmbedder, OpenAIEmbedder
from src.llm.openai_provider import OpenAIProvider
from src.llm.replay import ReplayProvider
from src.llm.rerank import FastEmbedReranker, Reranker
from src.observability.cost_tracker import CostTracker, Listino
from src.services.rag_config import RAGConfig


@cache  # un client per processo: tiene il suo pool di connessioni
def client_openai() -> AsyncOpenAI:
    chiave = settings.openai_api_key
    if not chiave:
        if settings.openai_base_url is None:  # l'SDK rifiuta una chiave vuota: meglio dire quale
            raise AppError(
                503,
                "LLM_NOT_CONFIGURED",
                "Manca OPENAI_API_KEY: il modello non è "
                "configurato (oppure indica OPENAI_BASE_URL)",
            )
        chiave = "non-serve"  # un server compatibile locale non la controlla, ma l'SDK la vuole
    # timeout scelto, non ereditato (il default è di dieci minuti)
    return AsyncOpenAI(
        api_key=chiave, base_url=settings.openai_base_url, timeout=60.0, max_retries=2
    )


@cache  # il replay legge i file una volta per processo
def _replay() -> ReplayProvider:
    return ReplayProvider(Path(settings.dati_generati))


def get_llm_provider() -> LLMProvider:
    """Il modello che genera, per una richiesta del servizio (senza tetto di chiamate)."""
    return provider_per_comando(None)


def provider_per_comando(tracker: CostTracker | None) -> LLMProvider:
    """Il modello che genera, con il contatore del comando che lo usa."""
    if settings.llm_provider == "replay":
        return _replay()
    return OpenAIProvider(client_openai(), settings.llm_model, Listino.da(settings), tracker)


@cache  # il modello locale si carica una volta per processo: pesa centinaia di megabyte
def _locale() -> FastEmbedEmbedder:
    return FastEmbedEmbedder(
        settings.embedding_model, settings.embedding_dim, settings.fastembed_cache_path
    )


def get_embedder() -> Embedder:
    # lo stesso modello per i chunk e per le domande: è la regola che non si viola
    return embedder_per_comando(None)


def embedder_per_comando(tracker: CostTracker | None) -> Embedder:
    if settings.embedder == "locale":
        return _locale()
    return OpenAIEmbedder(
        client_openai(),
        settings.embedding_model,
        settings.embedding_dim,
        Listino.da(settings),
        tracker,
    )

@cache  # un gigabyte di modello: uno per processo, e solo se una configurazione lo chiede
def _reranker() -> FastEmbedReranker:
    return FastEmbedReranker(settings.reranker_model, settings.fastembed_cache_path)


def get_reranker(cfg: RAGConfig) -> Reranker | None:
    return _reranker() if cfg.rerank else None
