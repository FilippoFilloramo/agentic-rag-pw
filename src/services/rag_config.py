# src/services/rag_config.py — gli interruttori del recupero: un campo per interruttore
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Vista = Literal["fixed", "hierarchical", "contextual"]
Recupero = Literal["vettoriale", "lessicale", "ibrido"]


class RAGConfig(BaseModel):
    """Una configurazione del recupero. I valori predefiniti sono il RAG di partenza.

    Ogni tecnica della giornata è un campo, non un secondo sistema: la vista dice quale chunking
    dell'indice si interroga, il recupero con quale ramo, `rerank` se un cross-encoder riordina
    i candidati, `k` quanti chunk arrivano al modello. Un esperimento cambia un campo solo:
    se ne cambia due, il numero che esce non si sa a chi attribuirlo.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vista: Vista = "fixed"
    recupero: Recupero = "vettoriale"
    rerank: bool = False
    k: int = Field(default=5, ge=1)

    @property
    def nome(self) -> str:
        """Il nome della configurazione, che è anche il nome del suo file in misure/."""
        return f"{self.vista}-{self.recupero}{'-rerank' if self.rerank else ''}-k{self.k}"

    def differenze(self, altra: "RAGConfig") -> list[str]:
        """I campi in cui due configurazioni differiscono: un confronto onesto ne ha uno."""
        return [c for c in RAGConfig.model_fields if getattr(self, c) != getattr(altra, c)]
