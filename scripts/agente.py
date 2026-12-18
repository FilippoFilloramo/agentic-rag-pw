# scripts/agente.py — l'agente sul banco, contro la migliore configurazione fissa
"""Misura l'agentic RAG sulle domande del golden set e lo confronta con la configurazione fissa.

Per ogni domanda a turno singolo l'agente decide se cercare, con quale vista, con quali parole e
quante volte, entro AGENTE_MAX_PASSI e AGENTE_BUDGET_USD. Il contesto dell'agente sono tutti i
chunk che le sue ricerche hanno restituito, fusi per posizione (RRF) come quelli della
multi-query: sui primi k si calcolano hit@k, MRR e nDCG@k, come per ogni altra riga del banco.
Scrive misure/agente.json e stampa il confronto.

Uso:
    uv run python -m scripts.agente --stima    # il conto, senza chiamare niente
    uv run python -m scripts.agente            # in replay rigioca; dal vivo genera

In replay le decisioni dell'agente vengono da data/generati/traiettorie_agente.jsonl, una per
passo, con la chiave «agente:<id>:passo-N»: gli strumenti girano davvero, il modello è
registrato. Basta cambiare il prompt o la descrizione di uno strumento perché le traiettorie
non valgano più (contesto_cambiato). Con LLM_PROVIDER=openai l'agente è il tuo modello, e il
comando ne registra le traiettorie al posto delle nostre.
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from scripts.banco import MISURE, RUOLO, fonte_del_chunk, scrivi, testi_della_vista
from src.agents.rag_agente import PROMPT_AGENTE, rispondi_con_agente
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.lib.golden import Caso, carica_casi, pertinente
from src.lib.metriche import hit_at_k, ndcg_at_k, posizione, reciprocal_rank
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.factory import embedder_per_comando, provider_per_comando
from src.llm.prompt import load_prompt
from src.llm.registro import Registratore
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.autocorrezione import astensione_corretta
from src.services.rag_service import MIGLIORE
from src.services.retrieval_service import RetrievalService, fondi_rrf

FILE = Path(settings.dati_generati) / "traiettorie_agente.jsonl"
K = 5
IN_PARALLELO = 8  # con un modello vero, otto richieste insieme e non cento
# Le righe del banco con cui l'agente si confronta: la migliore fissa senza reranker, che è
# quella che `banco --tutte` sceglie, e la migliore in assoluto, che ha il reranker
CONFRONTI = (MIGLIORE.nome, "fixed-lessicale-rerank-k5")


def stima(casi: list[Caso]) -> Stima:
    """Per eccesso: ogni domanda arriva al tetto dei passi, e ogni passo porta cinque chunk
    nuovi nel contesto."""
    if settings.llm_provider == "replay":
        return Stima(0, 0, 0, Decimal("0"))
    base = len(load_prompt(PROMPT_AGENTE)) + 1200  # il prompt e lo schema dello strumento
    per_passo = K * (settings.chunk_size + 300)
    passi = settings.agente_max_passi
    tokens_in = len(casi) * sum(tokens_stimati(base + n * per_passo) for n in range(passi))
    tokens_out = len(casi) * passi * 500
    return Stima(
        len(casi) * passi,
        tokens_in,
        tokens_out,
        Listino.da(settings).generazione(tokens_in, tokens_out),
    )


async def un_caso(
    caso: Caso, llm: LLMProvider, embedder: Embedder, totali: dict[str, list[str]]
) -> dict[str, Any]:
    async with AsyncSessionLocal() as s:
        esito = await rispondi_con_agente(
            caso.domanda,
            RUOLO,
            servizio=RetrievalService(s),
            embedder=embedder,
            llm=llm,
            soglia=settings.soglia_similarita,
            max_passi=settings.agente_max_passi,
            budget_usd=settings.agente_budget_usd,
            listino=Listino.da(settings),
        )
    contesto = fondi_rrf([r.chunks for r in esito.ricerche]) if esito.ricerche else []
    riga: dict[str, Any] = {
        "id": caso.id,
        "categoria": caso.categoria,
        "passi": esito.passi,
        "uscita": esito.uscita,
        "ricerche": [{"domanda": r.domanda, "vista": r.vista} for r in esito.ricerche],
        "chunks_visti": len(contesto),
        "contesto": [p.chunk_id for p in contesto[:K]],
        "fonti": [p.chunk_id for p in esito.fonti],
        "risposta": esito.risposta,
        "astenuta": esito.astenuta,
        "astensione_corretta": astensione_corretta(esito.risposta, esito.astenuta, caso.assente),
        "chiamate": esito.chiamate,
        "tokens": [esito.tokens_ingresso, esito.tokens_uscita],
        "costo_usd": float(esito.costo_usd),
        "riassunti_visti": sum(1 for p in contesto if p.metadata.get("membri")),
    }
    if caso.ha_un_chunk:
        atteso = caso.atteso or ""
        giudizi = [pertinente(fonte_del_chunk(p.content, p.metadata), atteso) for p in contesto]
        viste = {"hierarchical" if r.vista == "raptor" else r.vista for r in esito.ricerche}
        pertinenti = max((sum(pertinente(t, atteso) for t in totali[v]) for v in viste), default=0)
        riga |= {
            "posizione": posizione(giudizi[:K]),
            "hit_at_k": hit_at_k(giudizi, K),
            "mrr": reciprocal_rank(giudizi, K),
            "ndcg_at_k": ndcg_at_k(giudizi, K, pertinenti),
            "hit_fra_tutti_i_visti": hit_at_k(giudizi, len(giudizi) or 1),
            "risposta_con_l_atteso": not esito.astenuta and pertinente(esito.risposta, atteso),
        }
    return riga


def media(righe: list[dict[str, Any]], campo: str) -> float:
    return round(sum(float(r[campo]) for r in righe) / len(righe), 4) if righe else 0.0


def riassunto(righe: list[dict[str, Any]]) -> dict[str, Any]:
    misurabili = [r for r in righe if "hit_at_k" in r]
    famiglie = sorted({r["categoria"] for r in misurabili})
    return {
        "domande": len(misurabili),
        "metriche": {m: media(misurabili, m) for m in ("hit_at_k", "mrr", "ndcg_at_k")},
        "per_famiglia": {
            f: {
                "domande": len(g),
                **{m: media(g, m) for m in ("hit_at_k", "mrr", "ndcg_at_k")},
            }
            for f in famiglie
            if (g := [r for r in misurabili if r["categoria"] == f])
        },
        "hit_fra_tutti_i_visti": media(misurabili, "hit_fra_tutti_i_visti"),
        "risposte_con_l_atteso": sum(r["risposta_con_l_atteso"] for r in misurabili),
        "passi_medi": media(righe, "passi"),
        "ricerche_medie": round(sum(len(r["ricerche"]) for r in righe) / len(righe), 2),
        "chunks_visti_medi": media(righe, "chunks_visti"),
        "uscite": {
            u: sum(1 for r in righe if r["uscita"] == u) for u in ("model", "max_steps", "budget")
        },
        "costo_usd_per_richiesta": round(sum(r["costo_usd"] for r in righe) / len(righe), 6),
        "chiamate_per_richiesta": media(righe, "chiamate"),
        "astensione": {
            "domande": sum(1 for r in righe if r["categoria"] == "astensione"),
            "astenute": sum(1 for r in righe if r["categoria"] == "astensione" and r["astenuta"]),
            "corrette": sum(
                1 for r in righe if r["categoria"] == "astensione" and r["astensione_corretta"]
            ),
        },
        "insieme": {
            "domande": sum(1 for r in righe if r["categoria"] == "insieme"),
            "con_un_riassunto_nel_contesto": sum(
                1 for r in righe if r["categoria"] == "insieme" and r["riassunti_visti"]
            ),
        },
        "viste_usate": {
            v: sum(1 for r in righe for c in r["ricerche"] if c["vista"] == v)
            for v in ("contextual", "hierarchical", "raptor", "fixed")
        },
    }


def migliore_fissa() -> str | None:
    """La migliore riga fissa di misure/, con il criterio del banco: hit@5, MRR, nDCG@5."""
    righe = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(MISURE.glob("*-k5.json"))]
    if not righe:
        return None
    return str(max(righe, key=lambda m: tuple(m["metriche"].values()))["nome"])


def confronto(r: dict[str, Any]) -> list[dict[str, Any]]:
    """L'agente accanto alle righe fisse: la migliore della prima giornata senza reranker, la
    migliore della prima giornata, e la migliore di tutto il banco, trasformazioni comprese."""
    righe = []
    for nome in dict.fromkeys([*CONFRONTI, migliore_fissa() or CONFRONTI[0]]):
        file = MISURE / f"{nome}.json"
        if file.exists():
            m = json.loads(file.read_text(encoding="utf-8"))
            righe.append(
                {
                    "nome": nome,
                    "metriche": m["metriche"],
                    "per_famiglia": {f: v["hit_at_k"] for f, v in m["per_famiglia"].items()},
                }
            )
    righe.append(
        {
            "nome": "agente",
            "metriche": r["metriche"],
            "per_famiglia": {f: v["hit_at_k"] for f, v in r["per_famiglia"].items()},
        }
    )
    return righe


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="agente", description=__doc__.split("\n")[0])
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    args = p.parse_args(argv)
    casi = [c for c in carica_casi() if not c.storia]
    conto = stima(casi)
    print(
        f"{len(casi)} domande; tetto {settings.agente_max_passi} passi e "
        f"{settings.agente_budget_usd} USD per run"
    )
    print(conto.righe(f"l'agente con {settings.llm_model}, per eccesso"))
    if args.stima:
        return 0
    tracker = CostTracker(settings.max_chiamate)
    registro = None
    try:
        tracker.controlla_piano(conto)  # prima della prima chiamata, non a metà
        llm: LLMProvider = provider_per_comando(tracker)
        if settings.llm_provider != "replay":
            registro = Registratore(llm, lambda _: PROMPT_AGENTE, "seconda giornata, agente")
            llm = registro
        embedder = embedder_per_comando(tracker)
        async with AsyncSessionLocal() as s:
            totali = {
                v: await testi_della_vista(s, v) for v in ("fixed", "hierarchical", "contextual")
            }
        limite = asyncio.Semaphore(IN_PARALLELO)

        async def con_limite(caso: Caso) -> dict[str, Any]:
            async with limite:
                return await un_caso(caso, llm, embedder, totali)

        righe = list(await asyncio.gather(*(con_limite(c) for c in casi)))
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        if registro is not None:
            print(f"registrate in {FILE}: {registro.salva(FILE)}")
        await engine.dispose()
    r = riassunto(righe)
    tabella = confronto(r)
    print(f"\n{'':34} {'hit@5':>6} {'MRR':>6} {'nDCG@5':>7}")
    for t in tabella:
        m = t["metriche"]
        print(f"{t['nome']:34} {m['hit_at_k']:>6.1%} {m['mrr']:>6.3f} {m['ndcg_at_k']:>7.3f}")
    print(
        f"\npassi medi {r['passi_medi']}, ricerche medie {r['ricerche_medie']}, "
        f"uscite {r['uscite']}, costo per richiesta {r['costo_usd_per_richiesta']} USD"
    )
    print(f"astensione {r['astensione']}; insieme {r['insieme']}; viste {r['viste_usate']}")
    dati = {
        "nome": "agente",
        "data": datetime.now().isoformat(timespec="seconds"),
        "ambiente": {
            "prompt": PROMPT_AGENTE,
            "max_passi": settings.agente_max_passi,
            "budget_usd": str(settings.agente_budget_usd),
            "k": K,
            "ruolo": RUOLO,
            "embedder": settings.embedding_model,
        },
        **r,
        "confronto": tabella,
        "per_domanda": righe,
    }
    print(f"scritto {scrivi('agente', dati)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
