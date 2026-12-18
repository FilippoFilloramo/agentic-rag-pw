# scripts/verifica_golden.py — il golden set si verifica contro il corpus, non si rilegge
"""Controlla ogni domanda di evals/golden.jsonl contro data/corpus.json. Non usa il database.

Uso:
    uv run python -m scripts.verifica_golden

Per una domanda con una fonte: l'articolo esiste, e la risposta attesa sta nel suo testo (e nel
comma, se la fonte lo indica). Per una domanda di astensione, il contrario: il termine
dichiarato in `assente` NON sta nel corpus, perché un'astensione la cui risposta esiste non
prova niente. Una domanda di astensione senza `assente` è un errore: il controllo che manca è
proprio quello che serve.
"""

import sys
from collections import Counter

from src.lib.corpus import carica_articoli
from src.lib.golden import carica_casi, normalizza, pertinente


def problemi() -> list[str]:
    articoli = carica_articoli()
    tutto = normalizza(" ".join(a.testo for a in articoli))
    trovati: list[str] = []
    for c in carica_casi():
        if c.fonte is None:
            if not c.assente:
                trovati.append(f"{c.id}: domanda di astensione senza il campo «assente»")
            elif normalizza(c.assente) in tutto:
                trovati.append(f"{c.id}: «{c.assente}» è nel corpus, l'astensione non è provata")
            continue
        if any(pertinente(t.testo, c.atteso or "") for t in c.storia):
            trovati.append(f"{c.id}: la storia contiene già la risposta attesa")
        sigla, numero = c.fonte["sigla"], c.fonte["articolo"]
        if sigla == "*":
            continue  # una domanda d'insieme: nessun chunk la contiene da solo
        art = next((a for a in articoli if a.sigla == sigla and a.numero.startswith(numero)), None)
        if art is None:
            trovati.append(f"{c.id}: {sigla} {numero} non esiste nel corpus")
        elif not pertinente(art.testo, c.atteso or ""):
            trovati.append(f"{c.id}: «{c.atteso}» non compare in {sigla} {numero}")
        elif comma := c.fonte.get("comma"):
            commi = {k.numero.strip(): k.testo for k in art.commi}
            if comma not in commi:
                trovati.append(f"{c.id}: il comma {comma} non esiste in {sigla} {numero}")
            elif not pertinente(commi[comma], c.atteso or ""):
                trovati.append(f"{c.id}: «{c.atteso}» è in {numero} ma non nel comma {comma}")
    return trovati


def main() -> int:
    casi = carica_casi()
    print(f"golden set: {len(casi)} domande")
    print(
        "  per categoria: "
        + ", ".join(f"{k} {v}" for k, v in sorted(Counter(c.categoria for c in casi).items()))
    )
    trovati = problemi()
    for p in trovati:
        print(f"  - {p}")
    if trovati:
        print(f"{len(trovati)} problemi")
        return 1
    print("tutte le fonti esistono, le risposte attese sono nel testo citato,")
    print("e i termini delle domande di astensione non sono nel corpus.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
