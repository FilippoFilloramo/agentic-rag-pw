# scripts/controlla_modello.py — il modello della configurazione esiste ancora, e fino a quando?
"""Chiede al fornitore l'elenco dei modelli (GET /v1/models) e controlla quelli della
configurazione: se mancano, o se hanno una data di spegnimento. Da lanciare prima di ogni
edizione del corso, e prima di rigenerare gli artefatti.

Uso:
    uv run python -m scripts.controlla_modello

Esce con 0 se è tutto in ordine o se non c'è una chiave (non c'è niente da controllare),
con 1 se un modello manca o ha una data di spegnimento.
"""

import asyncio
import sys

import openai
from openai import AsyncOpenAI

from src.config import settings
from src.exceptions import AppError
from src.llm.factory import client_openai


def modelli_da_controllare() -> list[str]:
    modelli = [settings.llm_model]
    if settings.embedder == "openai":
        modelli.append(settings.embedding_model)
    return modelli


async def controlla(client: AsyncOpenAI, modelli: list[str]) -> list[str]:
    """I problemi trovati, uno per riga. Lista vuota: tutto in ordine."""
    elenco = {m.id: m async for m in client.models.list()}
    problemi: list[str] = []
    for nome in modelli:
        m = elenco.get(nome)
        if m is None:
            problemi.append(f"{nome}: non è fra i modelli disponibili con questa chiave")
            continue
        # il campo non è nel tipo dell'SDK: si legge dal dizionario, se il fornitore lo manda
        dati = m.to_dict()
        spegnimento = dati.get("shutdown_date") or dati.get("deprecation_date")
        if spegnimento:
            problemi.append(f"{nome}: si spegne il {spegnimento}. Aggiorna LLM_MODEL e i prezzi")
        else:
            print(f"{nome}: disponibile, nessuna data di spegnimento dichiarata")
    return problemi


async def main(argv: list[str]) -> int:
    del argv
    if not settings.openai_api_key and settings.openai_base_url is None:
        print("nessuna chiave (OPENAI_API_KEY vuota): niente da controllare, il flusso è offline")
        return 0
    try:
        problemi = await controlla(client_openai(), modelli_da_controllare())
    except AppError as e:
        print(f"controllo non riuscito: {e.message}")
        return 1
    except openai.APIError as e:  # chiave rifiutata, server irraggiungibile
        print(f"controllo non riuscito: il fornitore ha risposto {type(e).__name__}")
        return 1
    for p in problemi:
        print(f"ATTENZIONE {p}")
    return 1 if problemi else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
