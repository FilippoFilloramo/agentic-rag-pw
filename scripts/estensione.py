# scripts/estensione.py — estensione G2: trasformazione condizionale, prima e dopo
"""Misura la trasformazione condizionale contro la sua versione non condizionale.

La coppia differisce per un campo solo (`trasformazione_condizionale`) e usa la stessa
configurazione di base (`contextual-ibrido-hyde-k5`): la regola salta la chiamata al modello
quando la domanda cita già un articolo o usa almeno due termini tecnici del lessico normativo.
Scrive misure/estensione-condizionale.json e stampa il confronto.

Uso:
    uv run python -m scripts.estensione --stima
    uv run python -m scripts.estensione
"""

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from scripts.banco import GIORNATA, con, misura, scrivi, stima_banco
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.lib.golden import carica_casi
from src.llm.factory import embedder_per_comando
from src.llm.replay import ReplayProvider
from src.observability.cost_tracker import CostTracker
from src.services.rag_config import RAGConfig
from src.services.trasformazioni import serve_trasformazione

BASE: RAGConfig = con(GIORNATA[2], trasformazione="hyde")
CONDIZIONALE: RAGConfig = con(BASE, trasformazione_condizionale=True)
CONFRONTO = [BASE, CONDIZIONALE]


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="estensione", description=__doc__.split("\n")[0])
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    args = p.parse_args(argv)
    casi = [c for c in carica_casi() if c.ha_un_chunk]
    llm = ReplayProvider(Path(settings.dati_generati))
    if args.stima:
        conto = await stima_banco(CONFRONTO, casi, llm)
        print(conto.righe(f"l'estensione con {settings.embedding_model}"))
        return 0
    tracker = CostTracker(settings.max_chiamate)
    try:
        embedder = embedder_per_comando(tracker)
        async with AsyncSessionLocal() as s:
            esiti = [await misura(s, c, casi, embedder, None, llm) for c in CONFRONTO]
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        await engine.dispose()
    prima, dopo = esiti
    saltate = [
        c.id
        for c in casi
        if not serve_trasformazione(BASE.trasformazione, c.domanda, c.storia, True)
    ]
    delta = {
        m: round(dopo["metriche"][m] - prima["metriche"][m], 4)
        for m in ("hit_at_k", "mrr", "ndcg_at_k")
    }
    dati: dict[str, Any] = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "nome": "trasformazione condizionale",
        "coppia": [prima["nome"], dopo["nome"]],
        "campo": "trasformazione_condizionale",
        "domande": len(casi),
        "domande_saltate": len(saltate),
        "ids_saltate": saltate,
        "prima": {
            "nome": prima["nome"],
            "metriche": prima["metriche"],
            "latenza_ms": prima["latenza_ms"],
            "chiamate_trasformazione_per_richiesta": 1.0,
            "chiamate_totali_per_richiesta": 2.0,  # trasformazione + risposta
        },
        "dopo": {
            "nome": dopo["nome"],
            "metriche": dopo["metriche"],
            "latenza_ms": dopo["latenza_ms"],
            "chiamate_trasformazione_per_richiesta": round(1 - len(saltate) / len(casi), 2),
            "chiamate_totali_per_richiesta": round(2 - len(saltate) / len(casi), 2),
        },
        "delta": delta,
        "paragone": {
            "prima": prima["nome"],
            "dopo": dopo["nome"],
            "differenze": CONDIZIONALE.differenze(BASE),
        },
    }
    print(f"{len(casi)} domande; saltate dalla regola: {len(saltate)} ({', '.join(saltate)})")
    for r in esiti:
        m = r["metriche"]
        print(
            f"{r['nome']:46} hit@5 {m['hit_at_k']:>6.1%} MRR {m['mrr']:.3f} "
            f"nDCG {m['ndcg_at_k']:.3f} ms {r['latenza_ms']['mediana']:.1f}"
        )
    print(f"delta: {delta}")
    # le due righe entrano nel referto come qualsiasi altra configurazione misurata
    print(f"scritto {scrivi(prima['nome'], {**prima, 'paragone': None})}")
    print(f"scritto {scrivi(dopo['nome'], {**dopo, 'paragone': prima['nome']})}")
    print(f"scritto {scrivi('estensione-condizionale', dati)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
