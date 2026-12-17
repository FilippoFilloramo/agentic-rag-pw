# scripts/costruisci_indice.py — le viste dell'indice, dagli articoli della tabella documents
"""Costruisce una o più viste dell'indice con l'embedder della configurazione.

Uso:
    uv run python -m scripts.costruisci_indice --viste fixed
    uv run python -m scripts.costruisci_indice --viste fixed --stima
    uv run python -m scripts.costruisci_indice --viste fixed --campione 100

--stima     stampa quante chiamate a un modello servirebbero e quanto costerebbero, con i
            prezzi della configurazione, e non ne fa nessuna. Non scrive niente.
--campione  costruisce la vista sui primi N chunk: per misurare il tempo prima del tutto.

Una vista si ricostruisce da capo: i suoi chunk di prima si sostituiscono. Con l'embedder
locale non c'è nessuna chiamata a pagamento; con quello di OpenAI il comando rispetta
MAX_CHIAMATE, e si ferma prima della prima chiamata se il piano lo supererebbe.
"""

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Callable
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db.models import Document
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.llm.embedding import OpenAIEmbedder
from src.llm.factory import embedder_per_comando
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.ingest_service import Chunk, IngestService, chunks_fixed

Costruttore = Callable[[list[Document]], list[Chunk]]

# Le viste che questo progetto sa costruire. Le altre hanno già un nome e un posto nello
# schema (la colonna `vista`), e si aggiungono qui quando il codice che le produce esiste.
VISTE: dict[str, Costruttore] = {
    "fixed": lambda docs: chunks_fixed(docs, settings.chunk_size, settings.chunk_overlap),
}
VISTE_PREVISTE = ("hierarchical", "contextual", "raptor")


def stima_embedding(chunks: list[Chunk]) -> Stima:
    """Il conto dell'embedding, senza farlo: zero chiamate con l'embedder locale."""
    if settings.embedder == "locale":
        return Stima(0, 0, 0, Decimal("0"))
    chiamate = math.ceil(len(chunks) / OpenAIEmbedder.LOTTO)
    tokens = sum(tokens_stimati(len(f.content)) for f in chunks)
    return Stima(chiamate, tokens, 0, Listino.da(settings).embedding(tokens))


def leggi_argomenti(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="costruisci_indice", description=__doc__.split("\n")[0])
    p.add_argument(
        "--viste",
        nargs="+",
        required=True,
        metavar="VISTA",
        help=f"le viste da costruire: {', '.join(VISTE)}",
    )
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    p.add_argument("--campione", type=int, default=None, metavar="N", help="solo i primi N")
    return p.parse_args(argv)


async def _documenti(s: AsyncSession) -> list[Document]:
    return list((await s.scalars(select(Document).order_by(Document.ordine))).all())


async def main(argv: list[str]) -> int:
    args = leggi_argomenti(argv)
    for vista in args.viste:
        if vista in VISTE_PREVISTE:
            print(f"la vista '{vista}' non c'è ancora in questo progetto: la costruirai nel corso")
            return 2
        if vista not in VISTE:
            print(f"vista sconosciuta: '{vista}'. Quelle disponibili: {', '.join(VISTE)}")
            return 2

    try:
        async with AsyncSessionLocal() as s:
            documenti = await _documenti(s)
            if not documenti:
                print("la tabella documents è vuota: prima uv run python -m scripts.carica_corpus")
                return 1
            for vista in args.viste:
                chunks = VISTE[vista](documenti)[: args.campione]
                stima = stima_embedding(chunks)
                print(
                    f"vista {vista}: {len(chunks)} chunk "
                    f"(CHUNK_SIZE={settings.chunk_size}, CHUNK_OVERLAP={settings.chunk_overlap})"
                )
                print("  " + stima.righe(f"l'embedding con {settings.embedding_model}"))
                if args.stima:
                    continue
                tracker = CostTracker(settings.max_chiamate)
                tracker.controlla_piano(stima)  # prima della prima chiamata, non a metà
                await _costruisci(s, vista, chunks, tracker)
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        await engine.dispose()
    return 0


async def _costruisci(
    s: AsyncSession, vista: str, chunks: list[Chunk], tracker: CostTracker
) -> None:
    servizio = IngestService(s, embedder_per_comando(tracker))
    await servizio.controlla_dimensione()
    inizio = time.perf_counter()

    def avanzamento(fatti: int, totale: int) -> None:
        passato = time.perf_counter() - inizio
        print(f"  {fatti}/{totale} chunk · {passato:.0f} s · {fatti / passato:.0f} al secondo")

    scritti = await servizio.scrivi_vista(vista, chunks, avanzamento)
    durata = time.perf_counter() - inizio
    print(f"  vista {vista}: {scritti} chunk scritti in {durata:.1f} s")
    if tracker.chiamate:
        print(f"  chiamate al modello: {tracker.chiamate}, spesa {tracker.speso_usd:.4f} USD")


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
