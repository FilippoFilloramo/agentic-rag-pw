# scripts/costruisci_indice.py — le viste dell'indice, dagli articoli della tabella documents
"""Costruisce una o più viste dell'indice con l'embedder della configurazione.

Uso:
    uv run python -m scripts.costruisci_indice --viste fixed hierarchical contextual
    uv run python -m scripts.costruisci_indice --viste contextual --stima
    uv run python -m scripts.costruisci_indice --viste contextual --campione 100
    uv run python -m scripts.costruisci_indice --viste raptor --stima

--stima     stampa quante chiamate a un modello servirebbero e quanto costerebbero, con i
            prezzi della configurazione, e non ne fa nessuna. Non scrive niente.
--campione  costruisce la vista sui primi N chunk: per misurare il tempo prima del tutto.

Una vista si ricostruisce da capo: i suoi chunk di prima si sostituiscono. Con l'embedder
locale non c'è nessuna chiamata a pagamento; con quello di OpenAI il comando rispetta
MAX_CHIAMATE, e si ferma prima della prima chiamata se il piano lo supererebbe.

La vista `contextual` chiede anche una frase di contesto per chunk. In replay le frasi
vengono da data/generati/frasi_contesto.jsonl e non costano niente; con LLM_PROVIDER=openai le
scrive il tuo modello, una chiamata per chunk, e il comando le registra in quel file.

La vista `raptor` è l'albero dei riassunti sopra le foglie della `hierarchical`, che deve
esserci già: i grappoli si fanno sugli embedding che la `hierarchical` ha nel database. In
replay i riassunti vengono da data/generati/riassunti_raptor.jsonl, cercati per l'insieme dei
membri del grappolo; dal vivo li scrive il tuo modello, e il comando li registra lì.
"""

import argparse
import asyncio
import math
import sys
import time
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import settings
from src.db.models import Document, DocumentChunk
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError, RispostaNonRegistrataError
from src.llm.embedding import OpenAIEmbedder
from src.llm.factory import embedder_per_comando, provider_per_comando
from src.llm.prompt import load_prompt
from src.llm.registro import Registratore
from src.llm.replay import leggi_file, scrivi_artefatti
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.ingest_service import (
    PROMPT_CONTESTO,
    Chunk,
    IngestService,
    chunks_contextual,
    chunks_fixed,
    chunks_hierarchical,
    riga_frase,
)
from src.services.raptor import (
    FOGLIE_PER_GRAPPOLO,
    MAX_TOKENS,
    NEL_PROMPT,
    PROMPT_RIASSUNTO,
    TAGLIA,
    Nodo,
    costruisci_albero,
)

Costruttore = Callable[[list[Document]], list[Chunk]]
CHUNKING = (settings.chunk_size, settings.chunk_overlap)

# Le viste che questo progetto sa costruire. La contestuale parte dal chunking fisso: le frasi le
# aggiunge dopo, così il suo termine di paragone ha gli stessi chunk.
VISTE: dict[str, Costruttore] = {
    "fixed": lambda docs: chunks_fixed(docs, *CHUNKING),
    "hierarchical": lambda docs: chunks_hierarchical(docs, *CHUNKING),
    "contextual": lambda docs: chunks_fixed(docs, *CHUNKING),
}
FRASI = Path(settings.dati_generati) / "frasi_contesto.jsonl"
RIASSUNTI = Path(settings.dati_generati) / "riassunti_raptor.jsonl"
TOKEN_FRASE = 80  # per la stima: una frase di 25 parole, per eccesso


def stima_embedding(chunks: list[Chunk]) -> Stima:
    """Il conto dell'embedding, senza farlo: zero chiamate con l'embedder locale."""
    if settings.embedder == "locale":
        return Stima(0, 0, 0, Decimal("0"))
    chiamate = math.ceil(len(chunks) / OpenAIEmbedder.LOTTO)
    tokens = sum(tokens_stimati(len(f.content)) for f in chunks)
    return Stima(chiamate, tokens, 0, Listino.da(settings).embedding(tokens))


def stima_frasi(fissi: list[Chunk]) -> Stima:
    """Il conto delle frasi di contesto: una chiamata per chunk, zero in replay."""
    if settings.llm_provider == "replay":
        return Stima(0, 0, 0, Decimal("0"))
    prompt = len(load_prompt(PROMPT_CONTESTO)) + 300  # 300: decreto e intestazioni, per eccesso
    tokens_in = sum(tokens_stimati(prompt + len(f.content)) for f in fissi)
    tokens_out = len(fissi) * TOKEN_FRASE
    return Stima(
        len(fissi), tokens_in, tokens_out, Listino.da(settings).generazione(tokens_in, tokens_out)
    )


def leggi_argomenti(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="costruisci_indice", description=__doc__.split("\n")[0])
    p.add_argument(
        "--viste",
        nargs="+",
        required=True,
        metavar="VISTA",
        help=f"le viste da costruire: {', '.join(VISTE)}, raptor",
    )
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    p.add_argument("--campione", type=int, default=None, metavar="N", help="solo i primi N")
    return p.parse_args(argv)


async def _documenti(s: AsyncSession) -> list[Document]:
    return list((await s.scalars(select(Document).order_by(Document.ordine))).all())


async def main(argv: list[str]) -> int:
    args = leggi_argomenti(argv)
    for vista in args.viste:
        if vista not in (*VISTE, "raptor"):
            print(f"vista sconosciuta: '{vista}'. Quelle disponibili: {', '.join(VISTE)}, raptor")
            return 2

    try:
        async with AsyncSessionLocal() as s:
            documenti = await _documenti(s)
            if not documenti:
                print("la tabella documents è vuota: prima uv run python -m scripts.carica_corpus")
                return 1
            for vista in args.viste:
                if vista == "raptor":
                    if await _raptor(s, args.stima) != 0:
                        return 1
                    continue
                chunks = VISTE[vista](documenti)[: args.campione]
                stima = stima_embedding(chunks)
                if vista == "contextual":
                    stima = stima + stima_frasi(chunks)
                print(
                    f"vista {vista}: {len(chunks)} chunk "
                    f"(CHUNK_SIZE={settings.chunk_size}, CHUNK_OVERLAP={settings.chunk_overlap})"
                )
                cosa = f"l'embedding con {settings.embedding_model}"
                if vista == "contextual":  # la stima somma anche le frasi
                    cosa = f"le frasi di contesto e {cosa}"
                print("  " + stima.righe(cosa))
                if args.stima:
                    continue
                tracker = CostTracker(settings.max_chiamate)
                tracker.controlla_piano(stima)  # prima della prima chiamata, non a metà
                if vista == "contextual":
                    chunks = await _contestualizza(chunks, documenti, tracker)
                await _costruisci(s, vista, chunks, tracker)
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        await engine.dispose()
    return 0


async def _contestualizza(
    fissi: list[Chunk], documenti: list[Document], tracker: CostTracker
) -> list[Chunk]:
    """Le frasi di contesto davanti ai chunk fissi: dal replay, o dal modello e registrate."""
    per_id = {d.id: d for d in documenti}
    prompt = load_prompt(PROMPT_CONTESTO)
    inizio = time.perf_counter()
    try:
        coppie = await chunks_contextual(fissi, per_id, provider_per_comando(tracker), prompt)
    except RispostaNonRegistrataError as e:
        raise AppError(
            503,
            e.code,
            f"nessuna frase registrata per {e.chiave}: le frasi di data/generati valgono per il "
            "chunking del .env.example. Rigenerale con il tuo modello (LLM_PROVIDER=openai).",
        ) from e
    cambiate = sum(r.contesto_cambiato for _, r in coppie)
    print(f"  {len(coppie)} frasi di contesto in {time.perf_counter() - inizio:.1f} s")
    if cambiate:
        print(
            f"  attenzione: {cambiate} frasi registrate su un testo diverso dal chunk di oggi"
        )
    if settings.llm_provider != "replay":  # le frasi nuove diventano quelle del replay
        nuove = [riga_frase(prompt, f, per_id, r) for f, (_, r) in zip(fissi, coppie, strict=True)]
        righe = {r.chiave: r for r in leggi_file(FRASI)} | {r.chiave: r for r in nuove}
        scrivi_artefatti(FRASI, list(righe.values()))
        print(f"  registrate in {FRASI}: {len(nuove)} frasi nuove o rifatte")
    return [f for f, _ in coppie]


def stima_raptor(foglie: int) -> Stima:
    """Il conto dell'albero: un riassunto per grappolo, su due livelli, e i loro embedding."""
    primo = max(2, foglie // FOGLIE_PER_GRAPPOLO)
    nodi = primo + max(2, primo // FOGLIE_PER_GRAPPOLO)
    stima = Stima(0, 0, 0, Decimal("0"))
    if settings.llm_provider != "replay":
        prompt = len(load_prompt(PROMPT_RIASSUNTO)) + NEL_PROMPT * (TAGLIA + 5)
        tokens_in, tokens_out = nodi * tokens_stimati(prompt), nodi * MAX_TOKENS
        stima = Stima(
            nodi, tokens_in, tokens_out, Listino.da(settings).generazione(tokens_in, tokens_out)
        )
    if settings.embedder != "locale":  # i riassunti si vettorizzano due volte: grappoli e indice
        chiamate = 2 * math.ceil(nodi / OpenAIEmbedder.LOTTO)
        tokens = 2 * nodi * tokens_stimati(MAX_TOKENS * 4)
        stima = stima + Stima(chiamate, tokens, 0, Listino.da(settings).embedding(tokens))
    return stima


async def _foglie(s: AsyncSession) -> list[Nodo]:
    """Le foglie della vista gerarchica con i loro embedding, in ordine di id."""
    righe = await s.execute(
        select(
            DocumentChunk.id,
            DocumentChunk.content,
            DocumentChunk.visibility,
            DocumentChunk.embedding,
        )
        .where(DocumentChunk.vista == "hierarchical")
        .order_by(DocumentChunk.id)
    )
    return [Nodo(r.id, r.content, r.visibility, np.asarray(r.embedding, np.float64)) for r in righe]


async def _raptor(s: AsyncSession, solo_stima: bool) -> int:
    foglie = await _foglie(s)
    if not foglie:
        print("la vista raptor si costruisce sulla hierarchical: prima --viste hierarchical")
        return 1
    stima = stima_raptor(len(foglie))
    print(f"vista raptor: riassunti sopra {len(foglie)} foglie della hierarchical")
    print("  " + stima.righe(f"i riassunti con {settings.llm_model} e i loro embedding"))
    if solo_stima:
        return 0
    tracker = CostTracker(settings.max_chiamate)
    tracker.controlla_piano(stima)  # prima della prima chiamata, non a metà
    llm = provider_per_comando(tracker)
    registro = None
    if settings.llm_provider != "replay":
        registro = Registratore(llm, lambda _: PROMPT_RIASSUNTO, "riassunto di un grappolo")
        llm = registro
    embedder = embedder_per_comando(tracker)
    inizio = time.perf_counter()
    try:
        nodi, cambiati = await costruisci_albero(
            foglie, llm, embedder, load_prompt(PROMPT_RIASSUNTO)
        )
    except RispostaNonRegistrataError as e:
        raise AppError(
            503,
            e.code,
            f"nessun riassunto registrato per {e.chiave}: i riassunti di data/generati valgono "
            "per i grappoli della hierarchical costruita con il .env.example. Rigenerali con il "
            "tuo modello (LLM_PROVIDER=openai).",
        ) from e
    livelli = {liv: sum(1 for n in nodi if n.livello == liv) for liv in (1, 2)}
    print(
        f"  {len(nodi)} riassunti ({livelli[1]} e {livelli[2]} per livello) in "
        f"{time.perf_counter() - inizio:.1f} s"
    )
    if cambiati:
        print(
            f"  attenzione: {cambiati} riassunti registrati su chunk diversi da quelli di oggi"
        )
    if registro is not None:
        print(f"  registrati in {RIASSUNTI}: {registro.salva(RIASSUNTI)}")
    await _costruisci(s, "raptor", nodi, tracker)
    return 0


async def _costruisci(
    s: AsyncSession, vista: str, chunks: list[Chunk], tracker: CostTracker
) -> None:
    t0 = time.perf_counter()
    ingest = IngestService(s, embedder_per_comando(tracker))
    await ingest.controlla_dimensione()

    def progresso(fatti: int, totale: int) -> None:
        print(f"  embedding {fatti}/{totale}", end="\r", flush=True)

    n = await ingest.scrivi_vista(vista, chunks, avanzamento=progresso)
    dt = time.perf_counter() - t0
    dim = ingest.embedder.dimensione
    print(
        f"  {n} chunk nella vista '{vista}' in {dt:.1f} s "
        f"({dim} dimensioni, modello {ingest.embedder.modello})"
    )


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:])))
