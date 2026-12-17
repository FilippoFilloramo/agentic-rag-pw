# scripts/banco.py — il banco: una configurazione per volta, le stesse domande, un file per misura
"""Misura il recupero di una configurazione sulle domande del golden set che hanno un chunk
da trovare, e scrive il risultato in misure/<nome della configurazione>.json.

Uso:
    uv run python -m scripts.banco                                    # il RAG di partenza
    uv run python -m scripts.banco --vista hierarchical --recupero lessicale
    uv run python -m scripts.banco --vista fixed --recupero ibrido --rerank
    uv run python -m scripts.banco --tutte          # le configurazioni della giornata
    uv run python -m scripts.banco --rumore         # la stessa configurazione due volte
    uv run python -m scripts.banco --selettivita    # in quanti chunk sta ogni risposta attesa
    uv run python -m scripts.banco --tabella        # la tabella, dai file di misure/

Un chunk è pertinente se contiene la stringa attesa: un criterio grezzo, ma oggettivo,
gratuito e ripetibile. Non chiama nessun modello che genera. I numeri stanno nei file: chi li
riporta altrove li copia da lì, e chi li vuole rifare lancia lo stesso comando.
"""

import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visible_to
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.lib.golden import Caso, carica_casi, pertinente
from src.lib.metriche import hit_at_k, ndcg_at_k, posizione, reciprocal_rank
from src.llm.embedding import Embedder
from src.llm.factory import get_embedder, get_reranker
from src.llm.replay import leggi_file
from src.llm.rerank import Reranker
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import CANDIDATI, RetrievalService

MISURE = Path("misure")
FRASI = Path(settings.dati_generati) / "frasi_contesto.jsonl"
RUOLO = "operator"  # il corpus è tutto pubblico: ogni ruolo vede gli stessi chunk
# Una risposta attesa che non sta in nessun chunk rende la domanda impossibile; una che sta
# in troppi la rende banale. Fra le due, la domanda misura qualcosa.
SELETTIVITA = (1, 19)
P = RAGConfig()
# Le configurazioni della giornata. Ognuna, tranne la prima, cambia UN campo rispetto a una che
# la precede: è il suo termine di paragone.
GIORNATA = [
    P,
    RAGConfig(recupero="lessicale"),
    RAGConfig(recupero="ibrido"),
    RAGConfig(vista="hierarchical"),
    RAGConfig(vista="hierarchical", recupero="lessicale"),
    RAGConfig(vista="hierarchical", recupero="ibrido"),
    RAGConfig(vista="contextual"),
    RAGConfig(vista="contextual", recupero="lessicale"),
    RAGConfig(vista="contextual", recupero="ibrido"),
]


def paragone(cfg: RAGConfig, precedenti: list[RAGConfig]) -> RAGConfig | None:
    """La prima configurazione precedente che differisce da questa per un campo solo."""
    return next((p for p in precedenti if len(cfg.differenze(p)) == 1), None)


def fonte_del_chunk(contenuto: str, metadata: dict[str, Any]) -> str:
    """Il testo del corpus, senza la frase di contesto: la frase è generata, e se contenesse la
    risposta attesa farebbe contare come pertinente un chunk che non la contiene."""
    frase = metadata.get("frase")
    return contenuto.removeprefix(f"{frase}\n") if frase else contenuto


async def testi_della_vista(s: AsyncSession, vista: str) -> list[str]:
    righe = await s.execute(
        text(
            "SELECT content, chunk_metadata FROM document_chunks "
            "WHERE vista = :v AND visibility = ANY(:l) ORDER BY id"
        ),
        {"v": vista, "l": visible_to(RUOLO)},
    )
    return [fonte_del_chunk(r.content, r.chunk_metadata or {}) for r in righe]


def medie(righe: list[dict[str, Any]]) -> dict[str, float]:
    n = len(righe)
    return {m: round(sum(r[m] for r in righe) / n, 4) for m in ("hit_at_k", "mrr", "ndcg_at_k")}


async def misura(
    s: AsyncSession,
    cfg: RAGConfig,
    casi: list[Caso],
    embedder: Embedder,
    reranker: Reranker | None,
) -> dict[str, Any]:
    """Una configurazione sulle domande: le metriche, per famiglia, e la latenza per domanda."""
    fonti = await testi_della_vista(s, cfg.vista)
    if not fonti:
        raise SystemExit(
            f"la vista {cfg.vista} è vuota: costruiscila con scripts.costruisci_indice"
        )
    await embedder.embed_one("riscaldamento")  # il primo caricamento non è latenza di domanda
    if reranker is not None:
        await reranker.punteggi("riscaldamento", ["riscaldamento"])
    servizio = RetrievalService(s)
    righe: list[dict[str, Any]] = []
    for caso in casi:
        atteso = caso.atteso or ""
        inizio = time.perf_counter()
        risultati = await servizio.recupera(
            cfg,
            caso.domanda,
            RUOLO,
            embedder=embedder,
            soglia=settings.soglia_similarita,
            reranker=reranker,
        )
        latenza = (time.perf_counter() - inizio) * 1000
        giudizi = [
            pertinente(fonte_del_chunk(r.content, r.metadata), atteso) for r in risultati
        ]
        totali = sum(pertinente(t, atteso) for t in fonti)
        righe.append(
            {
                "id": caso.id,
                "categoria": caso.categoria,
                "posizione": posizione(giudizi),
                "hit_at_k": hit_at_k(giudizi, cfg.k),
                "mrr": reciprocal_rank(giudizi, cfg.k),
                "ndcg_at_k": ndcg_at_k(giudizi, cfg.k, totali),
                "pertinenti_nella_vista": totali,
                "latenza_ms": round(latenza, 1),
                "chunks": [r.chunk_id for r in risultati],
            }
        )
    famiglie = sorted({r["categoria"] for r in righe})
    latenze = [r["latenza_ms"] for r in righe]
    frasi = {r.provenienza.modello for r in leggi_file(FRASI)} if cfg.vista == "contextual" else ()
    return {
        "nome": cfg.nome,
        "configurazione": cfg.model_dump(),
        "data": datetime.now().isoformat(timespec="seconds"),
        "domande": len(righe),
        "metriche": medie(righe),
        "per_famiglia": {
            f: {"domande": len(g), **medie(g)}
            for f in famiglie
            if (g := [r for r in righe if r["categoria"] == f])
        },
        "latenza_ms": {
            "mediana": round(statistics.median(latenze), 1),
            "massima": max(latenze),
            "totale": round(sum(latenze), 1),
        },
        "ambiente": {
            "embedder": settings.embedding_model,
            "fastembed": version("fastembed"),
            "reranker": reranker.modello if reranker else None,
            "frasi_di_contesto": sorted(frasi) or None,  # chi ha scritto le frasi, se ci sono
            "chunks_nella_vista": len(fonti),
            "chunking": [settings.chunk_size, settings.chunk_overlap],
            "soglia_similarita": settings.soglia_similarita,
            "candidati": CANDIDATI,
            "ruolo": RUOLO,
        },
        "per_domanda": righe,
    }


def scrivi(nome: str, dati: dict[str, Any]) -> Path:
    MISURE.mkdir(exist_ok=True)
    file = MISURE / f"{nome}.json"
    file.write_bytes((json.dumps(dati, ensure_ascii=False, indent=1) + "\n").encode("utf-8"))
    return file


def stampa(esiti: list[dict[str, Any]]) -> None:
    print(f"\n{'configurazione':38} {'hit@k':>6} {'MRR':>6} {'nDCG@k':>6} {'ms':>7}")
    for e in esiti:
        m = e["metriche"]
        print(
            f"{e['nome']:38} {m['hit_at_k']:>6.1%} {m['mrr']:>6.3f} {m['ndcg_at_k']:>6.3f} "
            f"{e['latenza_ms']['mediana']:>7.1f}"
        )


async def selettivita(s: AsyncSession, casi: list[Caso]) -> int:
    """In quanti chunk di ogni vista sta ogni risposta attesa: deve stare in SELETTIVITA."""
    conti = {v: await testi_della_vista(s, v) for v in ("fixed", "hierarchical", "contextual")}
    viste = [v for v, testi in conti.items() if testi]
    tabella = {
        c.id: {v: sum(pertinente(t, c.atteso or "") for t in conti[v]) for v in viste} for c in casi
    }
    fuori = [
        f"{i} su {v}: {n}"
        for i, r in tabella.items()
        for v, n in r.items()
        if not SELETTIVITA[0] <= n <= SELETTIVITA[1]
    ]
    print(f"{'domanda':8} " + " ".join(f"{v:>13}" for v in viste))
    for i, r in tabella.items():
        print(f"{i:8} " + " ".join(f"{r[v]:>13}" for v in viste))
    print(f"\nfuori dall'intervallo {SELETTIVITA}: {', '.join(fuori) or 'nessuna'}")
    scrivi("selettivita", {"intervallo": SELETTIVITA, "conti": tabella, "fuori": fuori})
    return 1 if fuori else 0


def tabella() -> list[dict[str, Any]]:
    """Le misure delle configurazioni già scritte in misure/, per nome."""
    file = sorted(MISURE.glob("*-k*.json"))
    return [json.loads(f.read_text(encoding="utf-8")) for f in file if "-rumore" not in f.stem]


async def rumore(s: AsyncSession, cfg: RAGConfig, casi: list[Caso], embedder: Embedder) -> int:
    """La stessa configurazione due volte: quello che cambia fra i due giri è rumore, e una
    differenza fra due configurazioni più piccola di lui non è una differenza."""
    giri = [await misura(s, cfg, casi, embedder, get_reranker(cfg)) for _ in range(2)]
    uno, due = (g["metriche"] for g in giri)
    differenza = {m: round(abs(uno[m] - due[m]), 4) for m in uno}
    coppie = zip(giri[0]["per_domanda"], giri[1]["per_domanda"], strict=True)
    stessi = all(a["chunks"] == b["chunks"] for a, b in coppie)
    esito = {
        "configurazione": cfg.model_dump(),
        "data": giri[1]["data"],
        "metriche": [uno, due],
        "differenza": differenza,
        "stessi_chunks_in_ogni_domanda": stessi,
        "latenza_mediana_ms": [g["latenza_ms"]["mediana"] for g in giri],
    }
    print(f"scritto {scrivi(f'{cfg.nome}-rumore', esito)}")
    stampa(giri)
    print(f"\ndifferenza fra i due giri: {differenza}; stessi chunk: {stessi}")
    return 0


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="banco", description=__doc__.split("\n")[0])
    p.add_argument("--vista", default=P.vista, choices=["fixed", "hierarchical", "contextual"])
    p.add_argument("--recupero", default=P.recupero, choices=["vettoriale", "lessicale", "ibrido"])
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--k", type=int, default=P.k)
    modo = p.add_mutually_exclusive_group()
    for opzione in ("--tutte", "--rumore", "--selettivita", "--tabella"):
        modo.add_argument(opzione, action="store_true")
    args = p.parse_args(argv)
    if args.tabella:
        stampa(tabella())
        return 0
    cfg = RAGConfig(vista=args.vista, recupero=args.recupero, rerank=args.rerank, k=args.k)
    casi = [c for c in carica_casi() if c.ha_un_chunk]
    embedder = get_embedder()
    try:
        async with AsyncSessionLocal() as s:
            if args.selettivita:
                return await selettivita(s, casi)
            if args.rumore:
                return await rumore(s, cfg, casi, embedder)
            esiti: list[dict[str, Any]] = []
            for c in GIORNATA if args.tutte else [cfg]:
                termine = paragone(c, GIORNATA[: GIORNATA.index(c)]) if args.tutte else None
                if args.tutte and c != P and termine is None:
                    raise SystemExit(f"{c.nome} cambia più di un campo rispetto alle precedenti")
                esiti.append(await misura(s, c, casi, embedder, get_reranker(c)))
                esiti[-1]["paragone"] = termine.nome if termine else None
                print(f"scritto {scrivi(c.nome, esiti[-1])}")
            if args.tutte:  # la migliore, con il reranker: un campo solo in più
                migliore = max(esiti, key=lambda e: tuple(e["metriche"].values()))
                c = RAGConfig(**{**migliore["configurazione"], "rerank": True})
                esiti.append(await misura(s, c, casi, embedder, get_reranker(c)))
                esiti[-1]["paragone"] = migliore["nome"]
                print(f"scritto {scrivi(c.nome, esiti[-1])}")
            stampa(esiti)
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
