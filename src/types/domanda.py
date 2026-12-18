# src/types/domanda.py — il contratto dell'endpoint POST /domanda
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# partenza: il RAG del progetto di partenza; migliore: la migliore configurazione fissa senza
# reranker; agente: il recupero lo decide l'agente, entro un tetto ai passi e un budget
Modalita = Literal["partenza", "migliore", "agente"]


class DomandaRequest(BaseModel):
    # extra="forbid": un campo «ruolo» nel corpo è un errore 422, non un'opzione ignorata.
    # Il ruolo arriva dal token, e un client che prova a passarlo deve accorgersene.
    model_config = ConfigDict(extra="forbid")

    domanda: str = Field(..., min_length=5, max_length=1000)
    modalita: Modalita = "partenza"


class Fonte(BaseModel):
    """Un chunk che la risposta cita davvero."""

    chunk_id: str
    document_id: str | None
    articolo: str | None  # «Art. 106.»: l'articolo da cui il chunk comincia
    estratto: str
    similarita: float


class ConfigurazioneUsata(BaseModel):
    """Con che cosa è stata prodotta la risposta: chi la legge deve poterla rifare."""

    ruolo: str
    modalita: str = "partenza"
    vista: str  # «agente» quando le viste le sceglie l'agente
    ricerca: str
    top_k: int
    soglia_similarita: float
    embedder: str
    embedding_model: str
    llm_provider: str
    llm_model: str
    # solo con l'agente: quante volte ha chiesto al modello, come si è fermato, che cosa ha cercato
    passi: int | None = None
    uscita: str | None = None
    ricerche: list[dict[str, str]] | None = None


class Registrazione(BaseModel):
    """Solo in replay: la risposta è stata registrata, e qui c'è da dove viene."""

    modello: str
    data: str
    prompt: str
    # i messaggi di oggi non sono quelli registrati: le citazioni potrebbero non corrispondere
    contesto_cambiato: bool


class DomandaResponse(BaseModel):
    risposta: str
    fonti: list[Fonte]
    astenuta: bool  # il sistema ha detto di non sapere
    configurazione: ConfigurazioneUsata
    tokens: int
    costo_usd: float  # la sola generazione; zero in replay, e zero quando il modello non si chiama
    registrazione: Registrazione | None = None
