# scripts/carica_corpus.py — gli articoli di data/corpus.json nella tabella documents
"""Carica il corpus nel database della configurazione. Non chiama nessun modello.

Uso:
    uv run python -m scripts.carica_corpus

Ricaricare sostituisce: gli articoli di prima si cancellano, e con loro i chunk
dell'indice che ne derivano (che vanno quindi ricostruiti).
"""

import asyncio
import sys
import time

from sqlalchemy import delete, func, select

from src.db.models import Document, DocumentChunk
from src.db.session import AsyncSessionLocal, engine
from src.lib.corpus import CORPUS, Articolo, carica_articoli, e_abrogato


async def main(argv: list[str]) -> int:
    del argv  # nessuna opzione
    inizio = time.perf_counter()
    articoli = carica_articoli(CORPUS)
    async with AsyncSessionLocal() as s:
        chunks = await s.scalar(select(func.count()).select_from(DocumentChunk))
        await s.execute(delete(Document))  # a cascata, anche i chunk
        s.add_all(
            [
                Document(
                    id=a.id,
                    sigla=a.sigla,
                    ordine=i,
                    documento=a.documento,
                    eid=a.eid,
                    numero=a.numero,
                    rubrica=a.rubrica,
                    percorso=a.percorso,
                    commi=[c.model_dump() for c in a.commi],
                    testo=a.testo,
                    visibility="public",  # i testi di legge sono pubblici
                )
                for i, a in enumerate(articoli)
            ]
        )
        await s.commit()
    await engine.dispose()

    commi = sum(len(a.commi) for a in articoli)
    parole = sum(len(a.testo.split()) for a in articoli)
    abrogati = sum(1 for a in articoli if e_abrogato(a.testo))
    vuoti = sum(1 for a in articoli if not a.testo.strip())
    print(f"corpus caricato: {len(articoli)} articoli, {commi} commi, {parole} parole")
    print(f"  per decreto: {_per_sigla(articoli)}")
    print(f"  abrogati {abrogati} e senza testo {vuoti}: restano nel corpus, non nell'indice")
    if chunks:
        print(f"  cancellati anche {chunks} chunk dell'indice: ricostruiscilo")
    print(f"  in {time.perf_counter() - inizio:.1f} s")
    return 0


def _per_sigla(articoli: list[Articolo]) -> str:
    conti: dict[str, int] = {}
    for a in articoli:
        conti[a.sigla] = conti.get(a.sigla, 0) + 1
    return ", ".join(f"{k} {v}" for k, v in conti.items())


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
