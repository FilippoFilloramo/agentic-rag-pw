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
    uv run python -m scripts.banco --trasformazione hyde --recupero ibrido
    uv run python -m scripts.banco --g2             # trasformazioni e riassunti sulle 21 domande
    uv run python -m scripts.banco --multiturno     # le domande multi-turno, nude e riscritte
    uv run python -m scripts.banco --insieme        # le domande d'insieme: un riassunto entra?
    uv run python -m scripts.banco --g2 --stima     # il conto delle chiamate, senza farle

Un chunk è pertinente se contiene la stringa attesa: un criterio grezzo, ma oggettivo,
gratuito e ripetibile. Non chiama nessun modello che genera: le trasformazioni della domanda
le legge da data/generati/trasformazioni.jsonl (le scrive scripts.trasforma). Con l'embedder di
OpenAI vettorizza le domande a pagamento, quindi accetta --stima e rispetta MAX_CHIAMATE. I
numeri stanno nei file: chi li riporta altrove li copia da lì, e chi li vuole rifare lancia lo
stesso comando.
"""

import argparse
import asyncio
import json
import math
import statistics
import sys
import time
from datetime import datetime
from decimal import Decimal
from importlib.metadata import version
from pathlib import Path
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.acl import visible_to
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.lib.golden import Caso, carica_casi, pertinente
from src.lib.metriche import hit_at_k, ndcg_at_k, posizione, reciprocal_rank
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder, OpenAIEmbedder
from src.llm.factory import embedder_per_comando, get_reranker
from src.llm.replay import ReplayProvider, leggi_file
from src.llm.rerank import Reranker
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.rag_config import RAGConfig
from src.services.retrieval_service import CANDIDATI, RetrievalService
from src.services.trasformazioni import (
    TECNICHE,
    serve_trasformazione,
    testi_di_ricerca,
    testo_del_lessicale,
)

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
# Le trasformazioni della domanda servono al ramo vettoriale: si provano sulle configurazioni
# che ce l'hanno, la partenza e le tre ibride. Una configurazione solo lessicale non cambierebbe.
BASI = [P, GIORNATA[2], GIORNATA[5], GIORNATA[8]]
# La seconda giornata: ogni configurazione cambia UN campo rispetto a una della prima.
GIORNATA_2 = [RAGConfig(**{**b.model_dump(), "trasformazione": t}) for b in BASI for t in TECNICHE]
GIORNATA_2 += [RAGConfig(**{**GIORNATA[i].model_dump(), "riassunti": True}) for i in (3, 4, 5)]
# Le domande multi-turno, nude e riscritte, sulle basi e sulla migliore della prima giornata
MULTITURNO = [*BASI, GIORNATA[7]]
# Le domande d'insieme, con e senza i riassunti, sulle tre configurazioni della vista gerarchica
INSIEME = GIORNATA[3:6]


def paragone(cfg: RAGConfig, precedenti: list[RAGConfig]) -> RAGConfig | None:
    """La prima configurazione precedente che differisce da questa per un campo solo."""
    return next((p for p in precedenti if len(cfg.differenze(p)) == 1), None)


def fonte_del_chunk(contenuto: str, metadata: dict[str, Any]) -> str:
    """Il testo del corpus, senza la frase di contesto: la frase è generata, e se contenesse la
    risposta attesa farebbe contare come pertinente un chunk che non la contiene. Un
    riassunto RAPTOR è tutto generato: non conta mai."""
    if metadata.get("membri"):
        return ""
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
    llm: LLMProvider | None = None,
) -> dict[str, Any]:
    """Una configurazione sulle domande: le metriche, per famiglia, e la latenza per domanda.

    Con una trasformazione, `llm` dà i testi trasformati (in replay, quelli registrati); la
    latenza allora comprende la trasformazione, che in replay costa zero e dal vivo no.
    """
    if cfg.trasformazione != "nessuna" and llm is None:
        raise ValueError(f"{cfg.nome}: una trasformazione chiede un modello, e nessuno è dato")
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
        ricerche, lessicale = None, None
        if llm is not None and serve_trasformazione(
            cfg.trasformazione, caso.domanda, caso.storia, cfg.trasformazione_condizionale
        ):
            ricerche = await testi_di_ricerca(cfg.trasformazione, caso.domanda, caso.storia, llm)
            lessicale = testo_del_lessicale(cfg.trasformazione, caso.domanda, caso.storia, ricerche)
        risultati = await servizio.recupera(
            cfg,
            caso.domanda,
            RUOLO,
            embedder=embedder,
            soglia=settings.soglia_similarita,
            reranker=reranker,
            ricerche=ricerche,
            lessicale=lessicale,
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
                **({"ricerche": ricerche} if ricerche else {}),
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


async def rumore(
    s: AsyncSession,
    cfg: RAGConfig,
    casi: list[Caso],
    embedder: Embedder,
    llm: LLMProvider | None = None,
) -> int:
    """La stessa configurazione due volte: quello che cambia fra i due giri è rumore, e una
    differenza fra due configurazioni più piccola di lui non è una differenza."""
    giri = [await misura(s, cfg, casi, embedder, get_reranker(cfg), llm) for _ in range(2)]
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


async def multiturno(
    s: AsyncSession, casi: list[Caso], embedder: Embedder, llm: LLMProvider
) -> dict[str, Any]:
    """Le domande multi-turno, nude e riscritte con la storia: senza la storia la domanda non
    dice di che cosa parla, e il recupero non la trova; con la riscrittura deve trovarla. La
    riscritta la usano tutti e due i rami: è lei la domanda di chi chiede."""
    righe = []
    for base in MULTITURNO:
        coppia: dict[str, Any] = {}
        for t in ("nessuna", "riscrittura"):
            cfg = RAGConfig(**{**base.model_dump(), "trasformazione": t})
            esito = await misura(s, cfg, casi, embedder, None, llm)
            parte: dict[str, Any] = {
                "metriche": esito["metriche"],
                "posizioni": {r["id"]: r["posizione"] for r in esito["per_domanda"]},
            }
            if t != "nessuna":
                parte["ricerche"] = {r["id"]: r["ricerche"] for r in esito["per_domanda"]}
            coppia["nuda" if t == "nessuna" else "riscritta"] = parte
        righe.append({"base": base.nome, **coppia})
        n, r = coppia["nuda"]["metriche"], coppia["riscritta"]["metriche"]
        print(f"{base.nome:30} nuda {n['hit_at_k']:>6.1%}   riscritta {r['hit_at_k']:>6.1%}")
    esito = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "domande": [c.id for c in casi],
        "configurazioni": righe,
    }
    print(f"scritto {scrivi('multiturno', esito)}")
    return esito


async def insieme(s: AsyncSession, casi: list[Caso], embedder: Embedder) -> dict[str, Any]:
    """La misura binaria di una tecnica di capacità: fra i primi k di una domanda d'insieme
    entra un riassunto, sì o no? hit@5 qui non direbbe niente: la stringa attesa di queste
    domande («banche», «segreto») sta in centinaia di chunk."""
    servizio = RetrievalService(s)
    righe = []
    for base in INSIEME:
        riga: dict[str, Any] = {"base": base.nome}
        for acceso in (False, True):
            cfg = RAGConfig(**{**base.model_dump(), "riassunti": acceso})
            per_domanda = {}
            for caso in casi:
                risultati = await servizio.recupera(
                    cfg, caso.domanda, RUOLO, embedder=embedder, soglia=settings.soglia_similarita
                )
                nodi = [r for r in risultati if r.metadata.get("membri")]
                per_domanda[caso.id] = {
                    "riassunti": len(nodi),
                    "livelli": [r.metadata["livello"] for r in nodi],
                    "chunks": [r.chunk_id for r in risultati],
                }
            riga["acceso" if acceso else "spento"] = {
                "domande_con_un_riassunto": sum(1 for d in per_domanda.values() if d["riassunti"]),
                "per_domanda": per_domanda,
            }
        righe.append(riga)
        print(
            f"{base.nome:30} spento {riga['spento']['domande_con_un_riassunto']}/{len(casi)}"
            f"   acceso {riga['acceso']['domande_con_un_riassunto']}/{len(casi)}"
        )
    esito = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "k": P.k,
        "domande": [c.id for c in casi],
        "configurazioni": righe,
    }
    print(f"scritto {scrivi('raptor-insieme', esito)}")
    return esito


async def stima_banco(cfgs: list[RAGConfig], casi: list[Caso], llm: LLMProvider) -> Stima:
    """Il conto del banco prima di lanciarlo: con l'embedder locale zero chiamate; con quello di
    OpenAI una per il riscaldamento e una per ogni domanda che ha il ramo vettoriale."""
    if settings.embedder == "locale":
        return Stima(0, 0, 0, Decimal("0"))
    chiamate, caratteri = 0, 0
    for cfg in cfgs:
        chiamate += 1  # il riscaldamento
        if cfg.recupero == "lessicale":
            continue
        for caso in casi:
            if not serve_trasformazione(
                cfg.trasformazione, caso.domanda, caso.storia, cfg.trasformazione_condizionale
            ):
                testi = [caso.domanda]
            else:
                testi = await testi_di_ricerca(cfg.trasformazione, caso.domanda, caso.storia, llm)
            chiamate += math.ceil(len(testi) / OpenAIEmbedder.LOTTO)
            caratteri += sum(len(t) for t in testi)
    tokens = tokens_stimati(caratteri)
    return Stima(chiamate, tokens, 0, Listino.da(settings).embedding(tokens))


def piano_del_modo(args: argparse.Namespace, cfg: RAGConfig) -> list[RAGConfig]:
    """Le configurazioni che il modo scelto misurerà: servono a --stima prima di cominciare."""
    if args.multiturno:  # nude e riscritte
        return [*MULTITURNO, *(con(b, trasformazione="riscrittura") for b in MULTITURNO)]
    if args.insieme:
        return [*INSIEME, *(con(b, riassunti=True) for b in INSIEME)]
    if args.tutte:
        return [*GIORNATA, con(GIORNATA[7], rerank=True)]
    return GIORNATA_2 if args.g2 else [cfg, cfg] if args.rumore else [cfg]


def con(base: RAGConfig, **campi: str | bool | int) -> RAGConfig:
    """La stessa configurazione con un campo cambiato: il passo di ogni esperimento."""
    return RAGConfig(**{**base.model_dump(), **campi})


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="banco", description=__doc__.split("\n")[0])
    p.add_argument("--vista", default=P.vista, choices=["fixed", "hierarchical", "contextual"])
    p.add_argument("--recupero", default=P.recupero, choices=["vettoriale", "lessicale", "ibrido"])
    p.add_argument("--rerank", action="store_true")
    p.add_argument("--k", type=int, default=P.k)
    p.add_argument("--trasformazione", default=P.trasformazione, choices=["nessuna", *TECNICHE])
    p.add_argument("--riassunti", action="store_true", help="l'albero collassato di RAPTOR")
    p.add_argument("--stima", action="store_true", help="il conto delle chiamate, senza farle")
    modo = p.add_mutually_exclusive_group()
    for opzione in ("--tutte", "--rumore", "--selettivita", "--tabella", "--g2"):
        modo.add_argument(opzione, action="store_true")
    modo.add_argument("--multiturno", action="store_true")
    modo.add_argument("--insieme", action="store_true")
    args = p.parse_args(argv)
    if args.tabella:
        stampa(tabella())
        return 0
    cfg = RAGConfig(
        vista=args.vista,
        recupero=args.recupero,
        rerank=args.rerank,
        k=args.k,
        trasformazione=args.trasformazione,
        riassunti=args.riassunti,
    )
    tutti = carica_casi()
    casi = [c for c in tutti if c.ha_un_chunk]
    multi = [c for c in tutti if c.storia]
    d_insieme = [c for c in tutti if c.categoria == "insieme"]
    # le trasformazioni sono dati: il banco le legge sempre da data/generati/
    llm = ReplayProvider(Path(settings.dati_generati))
    domande = multi if args.multiturno else d_insieme if args.insieme else casi
    stima = Stima(0, 0, 0, Decimal("0"))
    if not args.selettivita:
        stima = await stima_banco(piano_del_modo(args, cfg), domande, llm)
        print(stima.righe(f"il banco con {settings.embedding_model}"))
    if args.stima:
        return 0
    tracker = CostTracker(settings.max_chiamate)
    try:
        tracker.controlla_piano(stima)  # prima della prima chiamata, non a metà
        embedder = embedder_per_comando(tracker)
        async with AsyncSessionLocal() as s:
            if args.selettivita:
                return await selettivita(s, [c for c in tutti if c.ha_una_fonte])
            if args.rumore:
                return await rumore(s, cfg, casi, embedder, llm)
            if args.multiturno:
                await multiturno(s, multi, embedder, llm)
                return 0
            if args.insieme:
                await insieme(s, d_insieme, embedder)
                return 0
            esiti: list[dict[str, Any]] = []
            precedenti = list(GIORNATA)
            for c in GIORNATA if args.tutte else GIORNATA_2 if args.g2 else [cfg]:
                termine = None
                if args.tutte or args.g2:
                    gia = GIORNATA[: GIORNATA.index(c)] if args.tutte else precedenti
                    termine = paragone(c, gia)
                    if c != P and termine is None:
                        raise SystemExit(
                            f"{c.nome} cambia più di un campo rispetto alle precedenti"
                        )
                    if args.g2:
                        precedenti.append(c)
                esiti.append(await misura(s, c, casi, embedder, get_reranker(c), llm))
                esiti[-1]["paragone"] = termine.nome if termine else None
                print(f"scritto {scrivi(c.nome, esiti[-1])}")
            if args.tutte:  # la migliore, con il reranker: un campo solo in più
                migliore = max(esiti, key=lambda e: tuple(e["metriche"].values()))
                c = RAGConfig(**{**migliore["configurazione"], "rerank": True})
                esiti.append(await misura(s, c, casi, embedder, get_reranker(c)))
                esiti[-1]["paragone"] = migliore["nome"]
                print(f"scritto {scrivi(c.nome, esiti[-1])}")
            stampa(esiti)
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        await engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
