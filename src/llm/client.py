# src/llm/client.py — il contratto di comportamento: un punto solo da cui entra il modello
from typing import Protocol

from src.llm.types import LLMResponse, Message, ToolSpec


class LLMProvider(Protocol):
    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        """La risposta intera, con il suo consumo e il suo costo; o le richieste di strumento.

        `chiave` identifica la chiamata in modo stabile: «risposta_base:L-01»,
        «agente:Q-03:passo-2». Il provider dal vivo la ignora; il replay la usa per trovare la
        risposta registrata. Non è il testo del prompt, e non deve esserlo: un carattere
        diverso nel prompt farebbe mancare la risposta senza dire perché.
        """
        ...
