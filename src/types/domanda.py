# src/types/domanda.py — il contratto dell'endpoint POST /domanda
from pydantic import BaseModel, ConfigDict, Field


class DomandaRequest(BaseModel):
    # extra="forbid": un campo «ruolo» nel corpo è un errore 422, non un'opzione ignorata.
    # Il ruolo arriva dal token, e un client che prova a passarlo deve accorgersene.
    model_config = ConfigDict(extra="forbid")

    domanda: str = Field(..., min_length=5, max_length=1000)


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
    vista: str
    ricerca: str
    top_k: int
    soglia_similarita: float
    embedder: str
    embedding_model: str
    llm_provider: str
    llm_model: str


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
