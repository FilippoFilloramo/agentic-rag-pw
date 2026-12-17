# src/llm/openai_provider.py — il contratto, tradotto nella lingua di OpenAI
import openai
from openai import AsyncOpenAI, omit
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

from src.exceptions import LLMProviderError
from src.llm.types import LLMResponse, Message, ToolCall, ToolSpec
from src.observability.cost_tracker import CostTracker, Listino


def _messaggi(messages: list[Message]) -> list[ChatCompletionMessageParam]:
    tradotti: list[ChatCompletionMessageParam] = []
    for m in messages:
        if m.role == "system":
            tradotti.append({"role": "system", "content": m.content})
        elif m.role == "user":
            tradotti.append({"role": "user", "content": m.content})
        elif m.role == "tool":  # il risultato di uno strumento, agganciato alla sua richiesta
            tradotti.append(
                {"role": "tool", "tool_call_id": m.tool_call_id or "", "content": m.content}
            )
        elif m.tool_calls:  # l'assistente che ha chiesto strumenti: rientra così com'era
            chiamate: list[ChatCompletionMessageFunctionToolCallParam] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in m.tool_calls
            ]
            tradotti.append({"role": "assistant", "content": m.content, "tool_calls": chiamate})
        else:
            tradotti.append({"role": "assistant", "content": m.content})
    return tradotti


def _strumenti(tools: list[ToolSpec]) -> list[ChatCompletionToolParam]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.parameters},
        }
        for t in tools
    ]


class OpenAIProvider:
    """Il modello dal vivo. Con OPENAI_BASE_URL parla con qualunque server compatibile."""

    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        listino: Listino,
        tracker: CostTracker | None = None,
    ) -> None:
        self._client = client  # creato una volta, dalla factory, e iniettato
        self._model = model  # dalla configurazione: qui non c'è nessun nome di modello
        self._listino = listino
        self._tracker = tracker  # i comandi lo passano: il tetto vale prima di ogni chiamata

    def _risposta(
        self, testo: str, usage: CompletionUsage | None, chiamate: list[ToolCall]
    ) -> LLMResponse:
        entrata, uscita = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        return LLMResponse(
            content=testo,
            tokens_ingresso=entrata,
            tokens_uscita=uscita,
            cost_usd=self._listino.generazione(entrata, uscita),
            model=self._model,
            tool_calls=chiamate,
        )

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        del chiave  # dal vivo la chiave non serve: la risposta si genera
        if self._tracker is not None:
            self._tracker.verifica()
        try:
            r = await self._client.chat.completions.create(
                model=self._model,
                messages=_messaggi(messages),
                max_completion_tokens=max_tokens,
                tools=_strumenti(tools) if tools else omit,
            )
        except openai.APIError as exc:  # dopo i tentativi dell'SDK: il guasto è del fornitore
            raise LLMProviderError("openai", str(exc)) from exc
        messaggio = r.choices[0].message
        chiamate = [
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
            for c in messaggio.tool_calls or []
            if c.type == "function"
        ]
        risposta = self._risposta(messaggio.content or "", r.usage, chiamate)
        if self._tracker is not None:
            self._tracker.registra(risposta.tokens_used, risposta.cost_usd)
        return risposta
