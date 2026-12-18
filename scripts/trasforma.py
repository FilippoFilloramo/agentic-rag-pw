# scripts/trasforma.py — le trasformazioni della domanda, per ogni domanda e ogni tecnica
"""Le quattro trasformazioni della domanda (riscrittura, multi-query, HyDE, step-back) per ogni
domanda del golden set che ha un chunk da trovare, multi-turno comprese.

Uso:
    uv run python -m scripts.trasforma --stima    # il conto, senza chiamare niente
    uv run python -m scripts.trasforma            # in replay controlla; dal vivo genera

In replay (LLM_PROVIDER=replay) controlla che ogni trasformazione sia registrata in
data/generati/trasformazioni.jsonl, e stampa quelle che mancano. Con LLM_PROVIDER=openai le
chiede al tuo modello, una chiamata per domanda e tecnica, rispettando MAX_CHIAMATE, e le
registra in quel file al posto delle nostre. Il banco le legge da lì.
"""

import argparse
import asyncio
import sys
from pathlib import Path

from src.config import settings
from src.exceptions import AppError, RispostaNonRegistrataError
from src.lib.golden import Caso, carica_casi
from src.llm.client import LLMProvider
from src.llm.factory import provider_per_comando
from src.llm.registro import Registratore
from src.observability.cost_tracker import CostTracker, Listino, Stima, tokens_stimati
from src.services.trasformazioni import (
    MAX_TOKENS,
    PROMPT,
    QUANTE,
    TECNICHE,
    messaggi_trasformazione,
    testi_di_ricerca,
)

FILE = Path(settings.dati_generati) / "trasformazioni.jsonl"
IN_PARALLELO = 8  # con un modello vero, otto richieste insieme e non cento
NOTA = "trasformazione della domanda per il banco della seconda giornata"


def richieste(casi: list[Caso]) -> list[tuple[str, Caso]]:
    return [(t, c) for c in casi for t in TECNICHE]


def stima(casi: list[Caso]) -> Stima:
    """Una chiamata per domanda e tecnica; in uscita il tetto intero, per eccesso."""
    if settings.llm_provider == "replay":
        return Stima(0, 0, 0, Listino.da(settings).generazione(0, 0))
    tokens_in = tokens_out = 0
    for t, c in richieste(casi):
        tokens_in += tokens_stimati(
            sum(len(m.content) for m in messaggi_trasformazione(t, c.domanda, c.storia))
        )
        tokens_out += MAX_TOKENS * QUANTE.get(t, 1)
    costo = Listino.da(settings).generazione(tokens_in, tokens_out)
    return Stima(len(richieste(casi)), tokens_in, tokens_out, costo)


async def trasforma_tutte(llm: LLMProvider, casi: list[Caso]) -> list[str]:
    """Tutte le trasformazioni, otto per volta; restituisce le chiavi che mancano."""
    limite = asyncio.Semaphore(IN_PARALLELO)
    mancanti: list[str] = []

    async def una(t: str, c: Caso) -> None:
        async with limite:
            try:
                await testi_di_ricerca(t, c.domanda, c.storia, llm)  # type: ignore[arg-type]
            except RispostaNonRegistrataError as e:
                mancanti.append(e.chiave)

    await asyncio.gather(*(una(t, c) for t, c in richieste(casi)))
    return sorted(mancanti)


async def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="trasforma", description=__doc__.split("\n")[0])
    p.add_argument("--stima", action="store_true", help="il conto, senza chiamare niente")
    args = p.parse_args(argv)
    casi = [c for c in carica_casi() if c.ha_una_fonte]
    conto = stima(casi)
    print(f"{len(casi)} domande x {len(TECNICHE)} tecniche")
    print(conto.righe(f"le trasformazioni con {settings.llm_model}"))
    if args.stima:
        return 0
    tracker = CostTracker(settings.max_chiamate)
    try:
        tracker.controlla_piano(conto)  # prima della prima chiamata, non a metà
        llm = provider_per_comando(tracker)
        if settings.llm_provider == "replay":
            mancanti = await trasforma_tutte(llm, casi)
            print(f"registrate: {len(richieste(casi)) - len(mancanti)}; mancanti: {len(mancanti)}")
            for chiave in mancanti:
                print(f"  - {chiave}")
            return 1 if mancanti else 0
        registro = Registratore(llm, lambda chiave: PROMPT[chiave.split(":")[1]], NOTA)
        await trasforma_tutte(registro, casi)
        print(f"registrate in {FILE}: {registro.salva(FILE)}")
        print(f"chiamate {tracker.chiamate}, spesa {tracker.speso_usd:.4f} USD")
    except AppError as e:
        print(f"fermato: {e.message}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
