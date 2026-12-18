# scripts/genera_risposte.py — le risposte del RAG di partenza alle domande del golden set
"""Rigenera data/generati/risposte_base.jsonl con il TUO modello (LLM_PROVIDER=openai).

Per ogni domanda di evals/golden.jsonl: recupera i chunk con la configurazione di
partenza, chiede la risposta al modello, la scrive con la sua provenienza. Le domande per cui
nessun chunk supera la soglia non chiamano il modello: lì il sistema si astiene da solo.

Uso:
    uv run python -m scripts.genera_risposte --stima    # il conto, senza chiamare niente
    uv run python -m scripts.genera_risposte            # rispetta MAX_CHIAMATE
    uv run python -m scripts.genera_risposte --uscita data/generati/mie_risposte.jsonl

Il file che esce sostituisce quello registrato: le tue risposte, con il tuo modello e la data
di oggi. Il replay da quel momento restituisce quelle.
"""

import argparse
import asyncio
import math
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.lib.golden import Caso, carica_casi
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder, OpenAIEmbedder
from src.llm.factory import embedder_per_comando, provider_per_comando
from src.llm.prompt import load_prompt
from src.llm.replay import Provenienza, RigaArtefatto, RispostaRegistrata, scrivi_artefatti
from src.llm.types import LLMResponse, Message, impronta_messaggi
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.rag_service import (
    PROMPT_SISTEMA,
    VISTA_DI_PARTENZA,
    chiave_risposta,
    messaggi_rag,
)
from src.services.retrieval_service import RetrievalService

USCITA = Path(settings.dati_generati) / "risposte_base.jsonl"
MAX_TOKENS_RISPOSTA = 500
RUOLO_DI_REGISTRAZIONE = "operator"  # il corpus è tutto pubblico: ogni ruolo vede gli stessi


@dataclass
class Richiesta:
    caso: Caso
    chiave: str
    messaggi: list[Message]


def stima_risposte(casi: list[Caso]) -> Stima:
    """Il conto per eccesso: ogni domanda chiama il modello, con il contesto pieno e la risposta
    lunga quanto il massimo. Non recupera niente, quindi non vettorizza niente."""
    prompt = len(load_prompt(PROMPT_SISTEMA))
    contesto = settings.top_k * (settings.chunk_size + 80)  # 80: l'etichetta di ogni chunk
    tokens_in = sum(tokens_stimati(prompt + contesto + len(c.domanda) + 40) for c in casi)
    tokens_out = len(casi) * MAX_TOKENS_RISPOSTA
    listino = Listino.da(settings)
    costo = listino.generazione(tokens_in, tokens_out)
    chiamate = len(casi)
    if settings.embedder == "openai":  # anche le domande si vettorizzano, a lotti
        chiamate += math.ceil(len(casi) / OpenAIEmbedder.LOTTO)
        costo += listino.embedding(sum(tokens_stimati(len(c.domanda)) for c in casi))
    return Stima(chiamate, tokens_in, tokens_out, costo)


async def prepara_richieste(
    s: AsyncSession, embedder: Embedder, casi: list[Caso]
) -> tuple[list[Richiesta], list[Caso]]:
    """Le richieste da mandare al modello, e i casi che non ne hanno bisogno (nessun chunk)."""
    prompt = load_prompt(PROMPT_SISTEMA)
    retrieval = RetrievalService(s)
    vettori = await embedder.embed([c.domanda for c in casi])
    richieste: list[Richiesta] = []
    senza_chunks: list[Caso] = []
    for caso, vettore in zip(casi, vettori, strict=True):
        chunks = await retrieval.search_for_user(
            vettore,
            RUOLO_DI_REGISTRAZIONE,
            vista=VISTA_DI_PARTENZA,
            top_k=settings.top_k,
            soglia=settings.soglia_similarita,
        )
        if not chunks:
            senza_chunks.append(caso)
            continue
        richieste.append(
            Richiesta(
                caso, chiave_risposta(caso.domanda), messaggi_rag(prompt, caso.domanda, chunks)
            )
        )
    return richieste, senza_chunks


def riga_artefatto(
    richiesta: Richiesta, risposta: LLMResponse, modello: str, oggi: date, note: str = ""
) -> RigaArtefatto:
    return RigaArtefatto(
        chiave=richiesta.chiave,
        risposta=RispostaRegistrata(
            content=risposta.content,
            tool_calls=risposta.tool_calls,
            tokens_ingresso=risposta.tokens_ingresso,
            tokens_uscita=risposta.tokens_uscita,
        ),
        provenienza=Provenienza(
            modello=modello,
            data=oggi,
            prompt=PROMPT_SISTEMA,
            impronta_prompt=impronta_messaggi(richiesta.messaggi),
            messaggi=richiesta.messaggi,
            note=note,
        ),
    )


async def genera(llm: LLMProvider, richieste: list[Richiesta]) -> list[RigaArtefatto]:
    oggi = date.today()
    righe: list[RigaArtefatto] = []
    for n, r in enumerate(richieste, start=1):
        risposta = await llm.complete(r.messaggi, max_tokens=MAX_TOKENS_RISPOSTA, chiave=r.chiave)
        righe.append(riga_artefatto(r, risposta, risposta.model, oggi))
        print(f"  {n}/{len(richieste)} {r.caso.id}")
    return righe


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="genera_risposte", description=__doc__.split("\n")[0])
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    p.add_argument("--uscita", type=Path, default=USCITA)
    args = p.parse_args(argv)

    casi = [
        c for c in carica_casi() if not c.storia
    ]  # una domanda multi-turno da sola non si capisce
    stima = stima_risposte(casi)
    print(stima.righe(f"{len(casi)} risposte con {settings.llm_model}"))
    if args.stima:
        return 0
    if settings.llm_provider != "openai":
        print(
            "LLM_PROVIDER=replay: le risposte registrate ci sono già. Per rigenerarle con il "
            "tuo modello metti LLM_PROVIDER=openai nel .env"
        )
        return 1

    tracker = CostTracker(settings.max_chiamate)
    try:
        tracker.controlla_piano(stima)  # prima della prima chiamata, non a metà
        async with AsyncSessionLocal() as s:
            richieste, senza = await prepara_richieste(s, embedder_per_comando(tracker), casi)
        righe = await genera(provider_per_comando(tracker), richieste)
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        await engine.dispose()
    scrivi_artefatti(args.uscita, righe)
    print(
        f"scritte {len(righe)} risposte in {args.uscita}; senza chunk sopra la soglia: "
        f"{', '.join(c.id for c in senza) or 'nessuna'}"
    )
    print(f"chiamate {tracker.chiamate}, spesa {tracker.speso_usd:.4f} USD")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
