# src/llm/embedding.py — i vettori, dallo stesso modello per i chunk e per le domande
import asyncio
import threading
from typing import TYPE_CHECKING, Protocol

import openai
from openai import AsyncOpenAI

from src.exceptions import DimensioneErrataError, LLMProviderError
from src.observability.cost_tracker import CostTracker, Listino

if TYPE_CHECKING:
    from fastembed import TextEmbedding


class Embedder(Protocol):
    """Chi trasforma testi in vettori. Due implementazioni, scelte da EMBEDDER."""

    dimensione: int
    modello: str

    async def embed(self, testi: list[str]) -> list[list[float]]:
        """I vettori di più testi, nello stesso ordine dei testi."""
        ...

    async def embed_one(self, testo: str) -> list[float]: ...


def _controlla(vettori: list[list[float]], dimensione: int, modello: str) -> list[list[float]]:
    """Un vettore della dimensione sbagliata non deve arrivare al database, né a una ricerca."""
    for v in vettori:
        if len(v) != dimensione:
            raise DimensioneErrataError(
                f"{modello} ha prodotto vettori da {len(v)}, la configurazione dice "
                f"EMBEDDING_DIM={dimensione}"
            )
    return vettori


class FastEmbedEmbedder:
    """L'embedder locale: un modello ONNX sul processore, senza chiave e senza costo.

    Il modello si carica alla prima richiesta, non alla costruzione: la prima volta lo
    scarica, e caricarlo costa qualche secondo che chi non lo usa non deve pagare.
    """

    LOTTO = 64  # quanti testi per passata del modello

    def __init__(
        self,
        modello: str,
        dimensione: int,
        cache_dir: str | None = None,
        threads: int | None = None,
    ) -> None:
        self.modello = modello
        self.dimensione = dimensione
        self._cache_dir = cache_dir
        self._threads = threads
        self._motore: TextEmbedding | None = None
        self._serratura = threading.Lock()

    def _carica(self) -> "TextEmbedding":
        with self._serratura:  # due richieste insieme non caricano il modello due volte
            if self._motore is None:
                from fastembed import TextEmbedding  # pesante: si importa solo quando serve

                self._motore = TextEmbedding(
                    model_name=self.modello, cache_dir=self._cache_dir, threads=self._threads
                )
            return self._motore

    def _embed_sincrono(self, testi: list[str]) -> list[list[float]]:
        vettori = [
            [float(x) for x in v] for v in self._carica().embed(testi, batch_size=self.LOTTO)
        ]
        return _controlla(vettori, self.dimensione, self.modello)

    async def embed(self, testi: list[str]) -> list[list[float]]:
        if not testi:
            return []
        # il calcolo è sincrono e lungo: in un thread, perché il servizio continui a rispondere
        return await asyncio.to_thread(self._embed_sincrono, testi)

    async def embed_one(self, testo: str) -> list[float]:
        return (await self.embed([testo]))[0]


class OpenAIEmbedder:
    """L'embedder via API: a lotti, perché una chiamata per testo moltiplica tempi e attese."""

    LOTTO = 256  # testi per chiamata: lontano dal limite di input dell'API

    def __init__(
        self,
        client: AsyncOpenAI,
        modello: str,
        dimensione: int,
        listino: Listino,
        tracker: CostTracker | None = None,
    ) -> None:
        self.client = client  # lo stesso della factory: un pool di connessioni per processo
        self.modello = modello
        self.dimensione = dimensione
        self._listino = listino
        self._tracker = tracker

    async def embed(self, testi: list[str]) -> list[list[float]]:
        vettori: list[list[float]] = []
        for inizio in range(0, len(testi), self.LOTTO):
            lotto = testi[inizio : inizio + self.LOTTO]
            if self._tracker is not None:
                self._tracker.verifica()
            try:
                r = await self.client.embeddings.create(model=self.modello, input=lotto)
            except openai.APIError as e:  # un guasto del fornitore è un 502, non un bug
                raise LLMProviderError("openai", str(e)) from e
            if self._tracker is not None:
                tokens = r.usage.total_tokens
                self._tracker.registra(tokens, self._listino.embedding(tokens))
            vettori += [item.embedding for item in sorted(r.data, key=lambda d: d.index)]
        return _controlla(vettori, self.dimensione, self.modello)

    async def embed_one(self, testo: str) -> list[float]:
        return (await self.embed([testo]))[0]
