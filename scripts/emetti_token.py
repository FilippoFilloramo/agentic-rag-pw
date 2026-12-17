# scripts/emetti_token.py — i token di prova, per due utenti con ruoli diversi
"""Emette token firmati con il JWT_SECRET della configurazione. Non c'è login né password:
il progetto verifica i token, non li rilascia, e questo script fa le veci del sistema che li
rilascerebbe.

Uso:
    uv run python -m scripts.emetti_token                     # i due utenti, con il ruolo
    uv run python -m scripts.emetti_token --utente mbianchi   # solo il token, per una variabile
"""

import argparse
import sys
from datetime import timedelta

from src.auth.acl import visible_to
from src.auth.tokens import create_access_token

# Due utenti di prova con ruoli diversi: vedono livelli di documenti diversi
UTENTI_DI_PROVA = {
    "mbianchi": "operator",  # operatore di filiale: pubblico e interno
    "grossi": "compliance_lead",  # responsabile Compliance: anche i documenti riservati
}


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="emetti_token", description="token di prova")
    p.add_argument("--utente", choices=sorted(UTENTI_DI_PROVA), default=None)
    p.add_argument("--minuti", type=int, default=240, help="durata del token (predefinita 240)")
    args = p.parse_args(argv)
    durata = timedelta(minutes=args.minuti)

    if args.utente is not None:  # solo il token: si assegna a una variabile così com'è
        print(create_access_token(args.utente, UTENTI_DI_PROVA[args.utente], durata))
        return 0
    for utente, ruolo in UTENTI_DI_PROVA.items():
        print(f"{utente} ({ruolo}, vede: {', '.join(visible_to(ruolo))})")
        print(f"  {create_access_token(utente, ruolo, durata)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
