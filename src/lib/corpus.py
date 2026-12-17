# src/lib/corpus.py — gli articoli di data/corpus.json, e le regole che li riguardano
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

CORPUS = Path("data/corpus.json")

# Un articolo abrogato resta nel decreto come una riga che dice che non c'è più: è contenuto
# vero del corpus e rumore nell'indice. La regola è una, ed è questa: chi la cambia cambia
# il numero dei chunk di ogni vista.
ABROGATO = re.compile(r"ARTICOLO\s+ABROGAT|^\s*\(\s*abrogat", re.IGNORECASE)


class Comma(BaseModel):
    numero: str
    testo: str


class Articolo(BaseModel):
    """Un oggetto di corpus.json."""

    documento: str  # il titolo del decreto
    sigla: str  # tub, antiriciclaggio, pagamenti
    eid: str  # art_106
    numero: str  # "Art. 106."
    rubrica: str
    percorso: list[str] = Field(default_factory=list)  # titolo, capo, sezione
    commi: list[Comma] = Field(default_factory=list)
    testo: str

    @property
    def id(self) -> str:
        return f"{self.sigla}:{self.eid}"


def carica_articoli(percorso: Path = CORPUS) -> list[Articolo]:
    righe = json.loads(percorso.read_text(encoding="utf-8"))
    return [Articolo.model_validate(r) for r in righe]


def e_abrogato(testo: str) -> bool:
    return bool(ABROGATO.search(testo))


def intestazione(numero: str, rubrica: str) -> str:
    """Ciò che identifica l'articolo in una citazione: «Art. 106. Albo degli intermediari»."""
    return f"{numero} {rubrica}".strip()
