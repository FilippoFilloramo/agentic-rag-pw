# tests/finti.py — i modelli finti: a livello HTTP, dove gli SDK lavorano davvero, e in memoria
import hashlib
import json
import math
import re
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import httpx2
from openai import AsyncOpenAI

from src.auth.deps import UserContext
from src.config import settings
from src.llm.types import LLMResponse, Message, ToolCall, ToolSpec

Gestore = Callable[[httpx2.Request], httpx2.Response]


class Registro:
    """Le richieste arrivate al finto, con il corpo JSON già letto."""

    def __init__(self) -> None:
        self.richieste: list[dict[str, Any]] = []
        self.percorsi: list[str] = []

    def annota(self, request: httpx2.Request) -> dict[str, Any]:
        corpo: dict[str, Any] = json.loads(request.content or b"{}")
        self.richieste.append(corpo)
        self.percorsi.append(request.url.path)
        return corpo


def openai_finto(gestore: Gestore, max_retries: int = 0) -> AsyncOpenAI:
    """Un client vero dell'SDK, con il trasporto HTTP sostituito: nessuna rete, nessun costo."""
    return AsyncOpenAI(
        api_key="sk-test",
        base_url="http://finto/v1",
        max_retries=max_retries,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(gestore)),
    )


def completion(
    testo: str | None,
    *,
    prompt: int = 100,
    uscita: int = 20,
    tool_calls: list[dict[str, Any]] | None = None,
) -> httpx2.Response:
    messaggio: dict[str, Any] = {"role": "assistant", "content": testo}
    if tool_calls:
        messaggio["tool_calls"] = tool_calls
    return httpx2.Response(
        200,
        json={
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": settings.llm_model,
            "choices": [
                {
                    "index": 0,
                    "message": messaggio,
                    "finish_reason": "tool_calls" if tool_calls else "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": uscita,
                "total_tokens": prompt + uscita,
            },
        },
    )


def chiamata(id_: str, nome: str, argomenti: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": id_,
        "type": "function",
        "function": {"name": nome, "arguments": json.dumps(argomenti)},
    }


def vettore(testo: str, dimensione: int) -> list[float]:
    """Un embedding finto ma coerente: le parole in comune avvicinano i testi."""
    v = [0.0] * dimensione
    for parola in re.findall(r"\w{3,}", testo.lower()):
        v[int(hashlib.md5(parola.encode()).hexdigest(), 16) % dimensione] += 1.0
    norma = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norma for x in v]


def gestore_embedding(dimensione: int, registro: Registro | None = None) -> Gestore:
    """L'API degli embedding, finta: un vettore per ogni testo, nell'ordine in cui arrivano."""

    def gestisci(r: httpx2.Request) -> httpx2.Response:
        corpo = registro.annota(r) if registro else json.loads(r.content)
        testi: list[str] = corpo["input"]
        return httpx2.Response(
            200,
            json={
                "object": "list",
                "model": "finto",
                "data": [
                    {"object": "embedding", "index": i, "embedding": vettore(t, dimensione)}
                    for i, t in enumerate(testi)
                ],
                "usage": {"prompt_tokens": 10, "total_tokens": 10},
            },
        )

    return gestisci


class EmbedderFinto:
    """L'embedder dei test che toccano il database: della dimensione della colonna, e istantaneo."""

    modello = "finto"

    def __init__(self, dimensione: int | None = None) -> None:
        self.dimensione = dimensione or settings.embedding_dim

    async def embed(self, testi: list[str]) -> list[list[float]]:
        return [vettore(t, self.dimensione) for t in testi]

    async def embed_one(self, testo: str) -> list[float]:
        return vettore(testo, self.dimensione)


class ModelloFisso:
    """Risponde con un testo scelto dal test, e ricorda che cosa ha ricevuto e con quale chiave."""

    def __init__(self, risposta: str) -> None:
        self.risposta = risposta
        self.ricevuti: list[list[Message]] = []
        self.chiavi: list[str] = []

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        self.ricevuti.append(messages)
        self.chiavi.append(chiave)
        return LLMResponse(
            content=self.risposta,
            tokens_ingresso=80,
            tokens_uscita=20,
            cost_usd=Decimal("0.0001"),
            model="finto",
        )


class ModelloScriptato:
    """Restituisce, passo dopo passo, le risposte che il test ha scritto: per l'agente."""

    def __init__(self, risposte: list[LLMResponse]) -> None:
        self.risposte = list(risposte)
        self.chiavi: list[str] = []
        self.strumenti_visti: list[list[str]] = []

    async def complete(
        self,
        messages: list[Message],
        max_tokens: int = 500,
        tools: list[ToolSpec] | None = None,
        *,
        chiave: str,
    ) -> LLMResponse:
        self.chiavi.append(chiave)
        self.strumenti_visti.append([t.name for t in tools or []])
        return self.risposte.pop(0)


def risposta_con_strumento(
    nome: str, argomenti: dict[str, Any], costo: str = "0.001"
) -> LLMResponse:
    return LLMResponse(
        content="",
        model="finto",
        cost_usd=Decimal(costo),
        tool_calls=[ToolCall(id=f"call_{nome}", name=nome, arguments=json.dumps(argomenti))],
    )


MARCO = UserContext(username="mbianchi", role="operator")  # vede pubblico e interno
GIULIA = UserContext(username="grossi", role="compliance_lead")  # vede anche il riservato
