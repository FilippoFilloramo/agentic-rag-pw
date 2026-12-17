# src/llm/rerank.py — il cross-encoder: legge domanda e chunk insieme, e dà un punteggio
import asyncio
import threading
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder


class Reranker(Protocol):
    modello: str

    async def punteggi(self, domanda: str, testi: list[str]) -> list[float]:
        """Un punteggio per testo, nello stesso ordine: più alto, più pertinente."""
        ...


class FastEmbedReranker:
    """Il reranker locale, un modello ONNX sul processore come l'embedder.

    Un embedder confronta due vettori calcolati ciascuno per conto suo; il cross-encoder legge
    la domanda e il chunk nella stessa passata, quindi giudica meglio e costa di più: una
    passata per ogni candidato, a ogni domanda. Per questo riordina i primi cinquanta del primo
    stadio, e non cerca: quello che il primo stadio non ha trovato, il reranker non lo vede.
    """

    def __init__(self, modello: str, cache_dir: str | None = None) -> None:
        self.modello = modello
        self._cache_dir = cache_dir
        self._motore: TextCrossEncoder | None = None
        self._serratura = threading.Lock()

    def _calcola(self, domanda: str, testi: list[str]) -> list[float]:
        with self._serratura:  # il modello pesa un gigabyte: si carica una volta, alla prima
            if self._motore is None:
                from fastembed.rerank.cross_encoder import TextCrossEncoder

                self._motore = TextCrossEncoder(self.modello, cache_dir=self._cache_dir)
        return [float(p) for p in self._motore.rerank(domanda, testi, batch_size=16)]

    async def punteggi(self, domanda: str, testi: list[str]) -> list[float]:
        return await asyncio.to_thread(self._calcola, domanda, testi) if testi else []
