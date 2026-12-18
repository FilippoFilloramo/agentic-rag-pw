# src/services/rag_config.py — gli interruttori del recupero: un campo per interruttore
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Vista = Literal["fixed", "hierarchical", "contextual"]
Recupero = Literal["vettoriale", "lessicale", "ibrido"]
Trasformazione = Literal["nessuna", "riscrittura", "multiquery", "hyde", "stepback"]


class RAGConfig(BaseModel):
    """Una configurazione del recupero. I valori predefiniti sono il RAG di partenza.

    Ogni tecnica è un campo, non un secondo sistema: la vista dice quale chunking dell'indice si
    interroga, il recupero con quale ramo, `rerank` se un cross-encoder riordina i candidati,
    `k` quanti chunk arrivano al modello, `trasformazione` che cosa si fa della domanda
    prima di cercarla, `riassunti` se i nodi dell'albero RAPTOR competono con le foglie. Un
    esperimento cambia un campo solo: se ne cambia due, il numero che esce non si sa a chi
    attribuirlo.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    vista: Vista = "fixed"
    recupero: Recupero = "vettoriale"
    rerank: bool = False
    k: int = Field(default=5, ge=1)
    trasformazione: Trasformazione = "nessuna"
    riassunti: bool = False
    # estensione G2: la trasformazione si salta quando la domanda è già formulata con i termini
    # della norma, o quando non porta un riferimento esplicito a un articolo (vedi trasformazioni)
    trasformazione_condizionale: bool = False

    @property
    def nome(self) -> str:
        """Il nome della configurazione, che è anche il nome del suo file in misure/."""
        nome = f"{self.vista}-{self.recupero}"
        if self.trasformazione != "nessuna":
            nome += f"-{self.trasformazione}"
            if self.trasformazione_condizionale:
                nome += "-condizionale"
        if self.riassunti:
            nome += "-raptor"
        return f"{nome}{'-rerank' if self.rerank else ''}-k{self.k}"

    @property
    def viste(self) -> list[str]:
        """Le viste che una ricerca interroga insieme: con i riassunti, l'albero collassato."""
        return [self.vista, "raptor"] if self.riassunti else [self.vista]

    def differenze(self, altra: "RAGConfig") -> list[str]:
        """I campi in cui due configurazioni differiscono: un confronto onesto ne ha uno."""
        return [c for c in RAGConfig.model_fields if getattr(self, c) != getattr(altra, c)]
