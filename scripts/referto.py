# scripts/referto.py — il costo per richiesta di ogni configurazione, accanto alle sue metriche
"""Il referto: per ogni configurazione misurata, hit@5, MRR, nDCG@5, latenza e costo per richiesta.

Non rimisura il recupero: legge i chunk che il banco ha già scritto in misure/ (per domanda),
ne prende il testo dal database e fa il conto di una richiesta vera con il contatore: le
chiamate al modello (la trasformazione, se c'è, e la risposta), i token stimati come fa --stima,
gli embedding della domanda, ai prezzi della configurazione. L'agente e l'autocorrezione portano
il loro costo nei loro file (scripts.agente, scripts.autocorrezione). Scrive misure/referto.json
e stampa la tabella in Markdown, la stessa del README.

Uso:
    uv run python -m scripts.referto

Il costo è quello che una richiesta avrebbe con il flusso a chiave (LLM_MODEL, PREZZO_* del
.env, embedding di OpenAI): senza chiave nessuna richiesta costa niente. La risposta in uscita
si conta con la risposta registrata per quella configurazione e quella domanda, dove c'è (il RAG
di partenza e la configurazione migliore); altrove con la lunghezza mediana di quelle.
"""

import asyncio
import json
import statistics
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import text

from scripts.banco import MISURE, scrivi
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.lib.golden import carica_casi
from src.llm.contatore import ContatoreLLM
from src.llm.prompt import load_prompt
from src.llm.replay import ReplayProvider, leggi_file
from src.observability.cost_tracker import Listino, tokens_stimati
from src.services.rag_config import RAGConfig
from src.services.rag_service import PROMPT_SISTEMA, chiave_risposta, messaggi_rag
from src.services.retrieval_service import RetrievalResult
from src.services.trasformazioni import serve_trasformazione, testi_di_ricerca


def file_delle_configurazioni() -> list[Path]:
    """Le righe del banco a k=5: non i giri del rumore, non il tetto a k=50."""
    return sorted(MISURE.glob("*-k5.json"))


async def chunks(ids: list[str]) -> dict[str, RetrievalResult]:
    async with AsyncSessionLocal() as s:
        righe = await s.execute(
            text(
                "SELECT id, document_id, content, chunk_metadata FROM document_chunks "
                "WHERE id = ANY(:ids)"
            ),
            {"ids": ids},
        )
        return {
            r.id: RetrievalResult(
                chunk_id=r.id,
                document_id=r.document_id,
                content=r.content,
                similarity=0.0,
                metadata=r.chunk_metadata or {},
            )
            for r in righe
        }


def uscite_registrate() -> dict[str, int]:
    """I token in uscita delle risposte registrate, per chiave: quelle del RAG di partenza e
    quelle della configurazione migliore (registrate da scripts.autocorrezione)."""
    cartella = Path(settings.dati_generati)
    righe = [
        *leggi_file(cartella / "risposte_base.jsonl"),
        *leggi_file(cartella / "autocorrezione.jsonl"),
    ]
    return {
        r.chiave: tokens_stimati(len(r.risposta.content))
        for r in righe
        if r.chiave.startswith(("risposta_base:", f"risposta:{PROMPT_SISTEMA}:"))
    }


async def costo_della_configurazione(
    dati: dict[str, Any], testi: dict[str, RetrievalResult], uscite: dict[str, int], mediana: int
) -> dict[str, Any]:
    cfg = RAGConfig(**dati["configurazione"])
    listino = Listino.da(settings)
    prompt = load_prompt(PROMPT_SISTEMA)
    casi = {c.id: c for c in carica_casi()}
    replay = ReplayProvider(Path(settings.dati_generati))
    chiamate, tin, tout, costo = 0, 0, 0, Decimal("0")
    for riga in dati["per_domanda"]:
        caso = casi[riga["id"]]
        contatore = ContatoreLLM(replay, listino)  # la trasformazione, con i suoi token
        if serve_trasformazione(
            cfg.trasformazione, caso.domanda, caso.storia, cfg.trasformazione_condizionale
        ):
            ricerche = await testi_di_ricerca(
                cfg.trasformazione, caso.domanda, caso.storia, contatore
            )
        else:
            ricerche = [caso.domanda]
        contesto = [testi[i] for i in riga["chunks"] if i in testi]
        entrata = tokens_stimati(
            sum(len(m.content) for m in messaggi_rag(prompt, caso.domanda, contesto))
        )
        vettorizzati = 0 if cfg.recupero == "lessicale" else tokens_stimati(sum(map(len, ricerche)))
        # la risposta registrata di questa configurazione, se c'è; se no la mediana di tutte
        uscita = uscite.get(chiave_risposta(caso.domanda, cfg), mediana)
        chiamate += contatore.chiamate + 1
        tin += contatore.tokens_ingresso + entrata
        tout += contatore.tokens_uscita + uscita
        costo += (
            contatore.costo_usd
            + listino.generazione(entrata, uscita)
            + listino.embedding(vettorizzati)
        )
    n = len(dati["per_domanda"])
    return {
        "nome": dati["nome"],
        "metriche": dati["metriche"],
        "latenza_mediana_ms": dati["latenza_ms"]["mediana"],
        "chiamate_per_richiesta": round(chiamate / n, 2),
        "tokens_ingresso_medi": round(tin / n),
        "tokens_uscita_medi": round(tout / n),
        "costo_usd_per_richiesta": round(float(costo) / n, 6),
    }


def righe_dai_file() -> list[dict[str, Any]]:
    """L'agente e l'autocorrezione: il costo l'hanno già contato i loro comandi."""
    righe = []
    agente = MISURE / "agente.json"
    if agente.exists():
        a = json.loads(agente.read_text(encoding="utf-8"))
        righe.append(
            {
                "nome": "agente",
                "metriche": a["metriche"],
                "latenza_mediana_ms": None,
                "chiamate_per_richiesta": a["chiamate_per_richiesta"],
                "passi_medi": a["passi_medi"],
                "costo_usd_per_richiesta": a["costo_usd_per_richiesta"],
            }
        )
    auto = MISURE / "autocorrezione.json"
    if auto.exists():
        d = json.loads(auto.read_text(encoding="utf-8"))
        for nome, c in d["colonne"].items():
            righe.append(
                {
                    "nome": f"{d['nome']}, {nome}",
                    "metriche": None,
                    "risposte_giuste": f"{c['risposte_giuste']}/{d['domande_con_risposta']}",
                    "astensioni": f"{c['astensioni_corrette']}/{d['domande_di_astensione']}",
                    "con_la_frase": f"{c['astensioni_con_la_frase']}/{d['domande_di_astensione']}",
                    "latenza_mediana_ms": None,
                    "chiamate_per_richiesta": c["chiamate_per_richiesta"],
                    "costo_usd_per_richiesta": c["costo_usd_per_richiesta"],
                }
            )
    return righe


def cifra(x: float, decimali: int) -> str:
    return f"{x:,.{decimali}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def markdown(righe: list[dict[str, Any]]) -> str:
    out = [
        "| Configurazione | hit@5 | MRR | nDCG@5 | latenza mediana (ms) | chiamate al modello "
        "| costo per richiesta (USD) |",
        "|---|--:|--:|--:|--:|--:|--:|",
    ]
    for r in righe:
        m = r["metriche"]
        if m:
            hit, mrr, ndcg = m["hit_at_k"] * 100, m["mrr"], m["ndcg_at_k"]
            metriche = f"{cifra(hit, 1)}% | {cifra(mrr, 3)} | {cifra(ndcg, 3)}"
        else:
            metriche = (
                f"risposte giuste {r['risposte_giuste']} | astensioni corrette {r['astensioni']} "
                f"| con la frase {r['con_la_frase']}"
            )
        latenza = "—" if r["latenza_mediana_ms"] is None else cifra(r["latenza_mediana_ms"], 1)
        out.append(
            f"| `{r['nome']}` | {metriche} | {latenza} | {cifra(r['chiamate_per_richiesta'], 2)} "
            f"| {cifra(r['costo_usd_per_richiesta'], 6)} |"
        )
    return "\n".join(out)


async def main() -> int:
    file = file_delle_configurazioni()
    dati = [json.loads(f.read_text(encoding="utf-8")) for f in file]
    ids = sorted({i for d in dati for r in d["per_domanda"] for i in r["chunks"]})
    try:
        testi = await chunks(ids)
    finally:
        await engine.dispose()
    uscite = uscite_registrate()
    mediana = int(statistics.median(uscite.values()))
    righe = [await costo_della_configurazione(d, testi, uscite, mediana) for d in dati]
    righe.sort(key=lambda r: r["costo_usd_per_richiesta"])
    righe += righe_dai_file()
    tabella = markdown(righe)
    print(tabella)
    esito = {
        "data": datetime.now().isoformat(timespec="seconds"),
        "listino_usd_1m": {
            "modello": settings.llm_model,
            "ingresso": str(settings.prezzo_ingresso_usd_1m),
            "uscita": str(settings.prezzo_uscita_usd_1m),
            "embedding": str(settings.prezzo_embedding_usd_1m),
        },
        "tokens_uscita_mediani_delle_risposte_registrate": mediana,
        "risposte_registrate": len(uscite),
        "righe": righe,
        "markdown": tabella,
    }
    print(f"\nscritto {scrivi('referto', esito)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
