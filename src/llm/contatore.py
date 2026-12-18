# src/llm/contatore.py — quante chiamate, quanti token, quanto: per richiesta o per comando
import json
from decimal import Decimal

from src.llm.client import LLMProvider
from src.llm.types import LLMResponse, Message, ToolSpec
from src.observability.cost_tracker import Listino, tokens_stimati


def stima_tokens(
    messages: list[Message], tools: list[ToolSpec] | None, r: LLMResponse
) -> tuple[int, int]:
    """I token di una chiamata, stimati dai caratteri come fa --stima: i messaggi e gli
    strumenti in ingresso, il testo e le richieste di strumento in uscita."""
    ingresso = sum(len(m.content) + sum(len(c.arguments) for c in m.tool_calls) for m in messages)
    ingresso += sum(len(json.dumps(t.model_dump(), ensure_ascii=False)) for t in tools or [])
    uscita = len(r.content) + sum(len(c.name) + len(c.arguments) for c in r.tool_calls)
    return tokens_stimati(ingresso), tokens_stimati(uscita)


class ContatoreLLM:
    """Conta le chiamate di chi lo usa, e ne somma token e costo.

    Dal vivo il costo è quello che il provider dichiara. In replay rileggere non costa niente,
    e allora il contatore mette nella risposta il costo che la stessa chiamata avrebbe con i
    prezzi della configurazione, sui token stimati: è così che il budget dell'agente si ferma
    nello stesso punto nei due flussi, e che il referto può dire quanto costa una richiesta
    anche a chi non ha una chiave.
    """

    def __init__(self, llm: LLMProvider, listino: Listino) -> None:
        self.llm = llm
        self.listino = listino
        self.chiamate = 0
        self.tokens_ingresso = 0
        self.tokens_uscita = 0
        self.costo_usd = Decimal("0")

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        r = await self.llm.complete(messages, max_tokens, tools, chiave=chiave)
        if r.provenienza is not None:  # una risposta registrata: il costo è quello a listino
            entrata, uscita = stima_tokens(messages, tools, r)
            r = r.model_copy(
                update={
                    "tokens_ingresso": entrata,
                    "tokens_uscita": uscita,
                    "cost_usd": self.listino.generazione(entrata, uscita),
                }
            )
        self.chiamate += 1
        self.tokens_ingresso += r.tokens_ingresso
        self.tokens_uscita += r.tokens_uscita
        self.costo_usd += r.cost_usd
        return r
