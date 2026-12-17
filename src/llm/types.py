# src/llm/types.py — i contratti di dato: i messaggi, gli strumenti, la risposta
import hashlib
import json
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolSpec(BaseModel):
    """Uno strumento, nella forma che conosce il tuo codice: ogni provider la traduce nella sua."""

    name: str
    description: str  # l'unica cosa che il modello legge per decidere se usarlo
    parameters: dict[str, Any]  # lo schema JSON degli argomenti


class ToolCall(BaseModel):
    """Il modello chiede di eseguire uno strumento. Non lo esegue: lo chiede."""

    id: str
    name: str
    arguments: str  # JSON prodotto dal modello: testo non fidato, da validare prima di usarlo


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: list[ToolCall] = Field(default_factory=list)  # l'assistente che chiede strumenti
    tool_call_id: str | None = None  # il risultato di uno strumento: a quale richiesta risponde


class LLMResponse(BaseModel):
    content: str
    tokens_ingresso: int = 0
    tokens_uscita: int = 0
    cost_usd: Decimal = Decimal("0")  # denaro: decimale, mai float
    model: str
    tool_calls: list[ToolCall] = Field(default_factory=list)  # vuota: il modello ha risposto
    # solo in replay: da dove viene la risposta registrata (modello, data, prompt)
    provenienza: dict[str, str] | None = None
    # solo in replay: i messaggi di oggi non sono quelli con cui la risposta è stata registrata
    contesto_cambiato: bool = False

    @property
    def tokens_used(self) -> int:
        return self.tokens_ingresso + self.tokens_uscita


def impronta_messaggi(messages: list[Message]) -> str:
    """Uguale per due conversazioni uguali, carattere per carattere: dice se il prompt è cambiato.

    Non è la chiave con cui si cerca una risposta registrata (quella è stabile per costruzione),
    è il controllo che la risposta trovata sia stata prodotta da questi stessi messaggi.
    """
    forma = [m.model_dump(mode="json", exclude_defaults=True) for m in messages]
    testo = json.dumps(forma, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(testo.encode("utf-8")).hexdigest()[:16]
