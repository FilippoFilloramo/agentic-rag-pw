# src/lib/golden.py — le domande di prova di evals/golden.jsonl
from functools import cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

GOLDEN = Path("evals/golden.jsonl")


class Caso(BaseModel):
    """Una riga del golden set. I campi che il codice non usa restano, e si leggono."""

    model_config = ConfigDict(extra="allow")

    id: str
    categoria: str
    tipo: str
    domanda: str
    fonte: dict[str, Any] | None = None
    atteso: str | None = None
    assente: str | None = None

    @property
    def ha_un_chunk(self) -> bool:
        """Se il recupero si può misurare: c'è una stringa attesa in un decreto preciso.

        Le domande d'insieme (fonte «*») e quelle di astensione riguardano la generazione.
        """
        return bool(self.atteso) and (self.fonte or {}).get("sigla") not in (None, "*")


def normalizza(testo: str) -> str:
    """Minuscole, apostrofi come spazi, spazi singoli: il confronto non dipende dalla grafia."""
    return " ".join(testo.lower().replace("'", " ").replace("’", " ").split())


def carica_casi(percorso: Path = GOLDEN) -> list[Caso]:
    righe = percorso.read_text(encoding="utf-8").splitlines()
    return [Caso.model_validate_json(r) for r in righe if r.strip()]


@cache
def _indice(percorso: Path) -> dict[str, str]:
    return {normalizza(c.domanda).rstrip(" ?.!"): c.id for c in carica_casi(percorso)}


def id_della_domanda(domanda: str, percorso: Path = GOLDEN) -> str | None:
    """L'id del caso che ha questa domanda, a meno di maiuscole, spazi e punto finale."""
    if not percorso.exists():
        return None
    return _indice(percorso).get(normalizza(domanda).rstrip(" ?.!"))


def pertinente(chunk: str, atteso: str) -> bool:
    """Il criterio del recupero: il chunk contiene la stringa attesa."""
    return normalizza(atteso) in normalizza(chunk)
