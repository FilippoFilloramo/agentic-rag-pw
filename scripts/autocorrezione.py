# scripts/autocorrezione.py — la difesa nel prompt contro la difesa nella struttura, misurate
"""Accorgersi di sbagliare: CRAG e Self-RAG contro una frase nel prompt, sulle stesse domande.

Sulla configurazione MIGLIORE (contextual-lessicale-k5), per le 21 domande con un chunk da
trovare e le 4 di astensione, quattro colonne: il prompt del generatore con la frase
dell'astensione e senza (la «modifica innocente» di chi lo riscrive per il tono), e per
ciascuno i controlli spenti e accesi. Scrive misure/autocorrezione.json e stampa la tabella.

Uso:
    uv run python -m scripts.autocorrezione --stima    # il conto, senza chiamare niente
    uv run python -m scripts.autocorrezione            # in replay legge; dal vivo genera

In replay le risposte e i giudizi vengono da data/generati/autocorrezione.jsonl. Con
LLM_PROVIDER=openai li scrive il tuo modello e il comando li registra lì; il conto per eccesso
supera il MAX_CHIAMATE di base, e --stima dice di quanto. Qui il rumore non è zero: il giudice
è un modello. Il comando lo misura chiedendo due volte i giudizi di CRAG sul primo tentativo.
"""

import argparse
import asyncio
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from scripts.banco import RUOLO, scrivi
from src.config import settings
from src.db.session import AsyncSessionLocal, engine
from src.exceptions import AppError
from src.lib.golden import Caso, carica_casi, pertinente
from src.llm.client import LLMProvider
from src.llm.contatore import ContatoreLLM
from src.llm.embedding import Embedder
from src.llm.factory import embedder_per_comando, provider_per_comando
from src.llm.prompt import load_prompt
from src.llm.registro import Registratore
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.autocorrezione import (
    PROMPT_FONDATEZZA,
    PROMPT_PERTINENZA,
    PROMPT_RIFORMULA,
    astensione_corretta,
    pertinenze,
    rispondi_con_controlli,
)
from src.services.rag_service import (
    MIGLIORE,
    PROMPT_SISTEMA,
    RIFIUTO,
    chiave_risposta,
    messaggi_rag,
)
from src.services.retrieval_service import RetrievalResult, RetrievalService

FILE = Path(settings.dati_generati) / "autocorrezione.jsonl"
IN_PARALLELO = 8  # con un modello vero, otto richieste insieme e non cento
# I due prompt del generatore: con la frase dell'astensione, e senza (tolta quella riga sola)
VARIANTI = {"con la frase": PROMPT_SISTEMA, "senza la frase": "rag_sistema_senza_astensione_v1"}
CHIAMATE_PER_ECCESSO = 2 + 1 + 2 * 6  # due risposte, CRAG, e per prompt due tentativi interi


def prompt_della_chiave(chiave: str) -> str:
    """Il prompt di sistema di ogni chiamata registrata, dal prefisso della sua chiave."""
    tipo, resto = chiave.split(":", 1)
    if tipo == "crag":
        return PROMPT_PERTINENZA
    if tipo == "fondatezza":
        return PROMPT_FONDATEZZA
    if tipo == "riformula":
        return PROMPT_RIFORMULA
    return resto.split(":", 1)[0]  # risposta: e risposta_controllata: portano il prompt


def giudica(caso: Caso, testo: str, astenuta: bool) -> dict[str, bool]:
    """Che cosa ha fatto la risposta. Le domande con un chunk vogliono la stringa attesa;
    quelle di astensione si contano due volte: con la frase esatta, che un sistema sa contare,
    e con il criterio delle risposte corrette (astensione_corretta)."""
    if caso.atteso:
        return {"giusta": not astenuta and pertinente(testo, caso.atteso), "astenuta": astenuta}
    return {"astenuta": astenuta, "corretta": astensione_corretta(testo, astenuta, caso.assente)}


def stima(casi: list[Caso]) -> Stima:
    if settings.llm_provider == "replay":
        return Stima(0, 0, 0, Decimal("0"))
    chiamate = len(casi) * CHIAMATE_PER_ECCESSO + len(casi)  # più il secondo giro di CRAG
    contesto = len(load_prompt(PROMPT_SISTEMA)) + settings.top_k * (settings.chunk_size + 200)
    tokens_in = chiamate * tokens_stimati(contesto)
    tokens_out = chiamate * 500
    return Stima(
        chiamate, tokens_in, tokens_out, Listino.da(settings).generazione(tokens_in, tokens_out)
    )


async def un_caso(caso: Caso, llm: LLMProvider, embedder: Embedder) -> dict[str, Any]:
    listino = Listino.da(settings)
    async with AsyncSessionLocal() as s:
        servizio = RetrievalService(s)

        async def recupera(domanda: str) -> list[RetrievalResult]:
            return await servizio.recupera(
                MIGLIORE, domanda, RUOLO, embedder=embedder, soglia=settings.soglia_similarita
            )

        chunks = await recupera(caso.domanda)
        chiave_domanda = f"{MIGLIORE.nome}:{caso.id}"
        # il rumore del giudice: gli stessi chunk, giudicati una seconda volta
        secondo = await pertinenze(llm, caso.domanda, chunks, f"crag:{chiave_domanda}:giro-2")
        esito: dict[str, Any] = {
            "id": caso.id,
            "categoria": caso.categoria,
            "secondo_giro": secondo,
        }
        for nome, nome_prompt in VARIANTI.items():
            prompt = load_prompt(nome_prompt)
            spento = ContatoreLLM(llm, listino)
            r = await spento.complete(
                messaggi_rag(prompt, caso.domanda, chunks),
                max_tokens=500,
                chiave=chiave_risposta(caso.domanda, MIGLIORE, nome_prompt),
            )
            acceso = ContatoreLLM(llm, listino)
            testo, traccia = await rispondi_con_controlli(
                caso.domanda,
                recupera,
                acceso,
                prompt,
                chiave_domanda=chiave_domanda,
                variante=nome_prompt,
            )
            esito[nome] = {
                "spenti": {
                    "risposta": r.content,
                    **giudica(caso, r.content, RIFIUTO in r.content),
                    "chiamate": spento.chiamate,
                    "costo_usd": float(spento.costo_usd),
                },
                "accesi": {
                    "risposta": testo,
                    **giudica(caso, testo, traccia.astenuta or RIFIUTO in testo),
                    "chiamate": acceso.chiamate,
                    "costo_usd": float(acceso.costo_usd),
                    "traccia": vars(traccia),
                },
            }
        return esito


def riassunto(esiti: list[dict[str, Any]]) -> dict[str, Any]:
    """La tabella: per prompt e per controlli, quante giuste, quante astensioni, e il costo."""
    con_risposta = [e for e in esiti if e["categoria"] != "astensione"]
    astensione = [e for e in esiti if e["categoria"] == "astensione"]
    colonne: dict[str, Any] = {}
    for nome in VARIANTI:
        for stato in ("spenti", "accesi"):
            righe = [e[nome][stato] for e in esiti]
            colonne[f"{nome}, controlli {stato}"] = {
                "risposte_giuste": sum(e[nome][stato]["giusta"] for e in con_risposta),
                "astensioni_su_domande_con_risposta": sum(
                    e[nome][stato]["astenuta"] for e in con_risposta
                ),
                "astensioni_con_la_frase": sum(e[nome][stato]["astenuta"] for e in astensione),
                "astensioni_corrette": sum(e[nome][stato]["corretta"] for e in astensione),
                "chiamate_per_richiesta": round(sum(r["chiamate"] for r in righe) / len(righe), 2),
                "costo_usd_per_richiesta": round(
                    sum(r["costo_usd"] for r in righe) / len(righe), 6
                ),
            }
    tracce = [e[n]["accesi"]["traccia"] for e in esiti for n in VARIANTI]
    primo = [e[n]["accesi"]["traccia"] for e in esiti for n in list(VARIANTI)[:1]]
    recuperati = sum(t["chunks_recuperati"][0] for t in primo)
    tenuti = sum(t["chunks_tenuti"][0] for t in primo)
    uguali = sum(
        a == b
        for e, t in zip(esiti, primo, strict=True)
        for a, b in zip(e["secondo_giro"], t["giudizi"][0], strict=True)
    )
    return {
        "domande_con_risposta": len(con_risposta),
        "domande_di_astensione": len(astensione),
        "colonne": colonne,
        "crag_primo_tentativo": {
            "chunks_recuperati": recuperati,
            "chunks_scartati": recuperati - tenuti,
            "domande_senza_chunks_pertinenti": sum(
                1 for t in primo if not t["chunks_tenuti"][0]
            ),
        },
        "ritentativi": sum(t["tentativi"] - 1 for t in tracce),
        "esiti_dei_controlli": {
            esito: sum(1 for t in tracce if t["esito"] == esito)
            for esito in sorted({t["esito"] for t in tracce})
        },
        "rumore_del_giudice": {
            "giudizi_confrontati": recuperati,
            "giudizi_uguali_nei_due_giri": uguali,
            "domande_con_lo_stesso_numero_di_chunks_tenuti": sum(
                sum(e["secondo_giro"]) == t["chunks_tenuti"][0]
                for e, t in zip(esiti, primo, strict=True)
            ),
        },
    }


def stampa(r: dict[str, Any]) -> None:
    n, a = r["domande_con_risposta"], r["domande_di_astensione"]
    print(f"\n{'':36} {'giuste':>8} {'astenute a torto':>17} {'astensioni':>11} {'corrette':>9}")
    for nome, c in r["colonne"].items():
        print(
            f"{nome:36} {c['risposte_giuste']:>5}/{n} {c['astensioni_su_domande_con_risposta']:>14}"
            f"/{n} {c['astensioni_con_la_frase']:>9}/{a} {c['astensioni_corrette']:>7}/{a}"
        )
    print(f"\nCRAG al primo tentativo: {r['crag_primo_tentativo']}")
    print(f"ritentativi: {r['ritentativi']}; esiti: {r['esiti_dei_controlli']}")
    print(f"rumore del giudice: {r['rumore_del_giudice']}")


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="autocorrezione", description=__doc__.split("\n")[0])
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    args = p.parse_args(argv)
    casi = [c for c in carica_casi() if c.ha_un_chunk or c.categoria == "astensione"]
    conto = stima(casi)
    print(f"{len(casi)} domande sulla configurazione {MIGLIORE.nome}")
    print(conto.righe(f"risposte e giudizi con {settings.llm_model}, per eccesso"))
    if args.stima:
        return 0
    tracker = CostTracker(settings.max_chiamate)
    registro = None
    try:
        tracker.controlla_piano(conto)  # prima della prima chiamata, non a metà
        llm: LLMProvider = provider_per_comando(tracker)
        if settings.llm_provider != "replay":
            registro = Registratore(llm, prompt_della_chiave, "seconda giornata, autocorrezione")
            llm = registro
        embedder = embedder_per_comando(tracker)
        limite = asyncio.Semaphore(IN_PARALLELO)

        async def con_limite(caso: Caso) -> dict[str, Any]:
            async with limite:
                return await un_caso(caso, llm, embedder)

        esiti = list(await asyncio.gather(*(con_limite(c) for c in casi)))
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    finally:
        if registro is not None:
            print(f"registrate in {FILE}: {registro.salva(FILE)}")
        await engine.dispose()
    r = riassunto(esiti)
    stampa(r)
    dati = {
        "configurazione": MIGLIORE.model_dump(),
        "nome": MIGLIORE.nome,
        "data": datetime.now().isoformat(timespec="seconds"),
        "prompt": VARIANTI,
        **r,
        "per_domanda": esiti,
    }
    print(f"scritto {scrivi('autocorrezione', dati)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
