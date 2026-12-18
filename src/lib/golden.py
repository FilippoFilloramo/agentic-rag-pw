# src/lib/golden.py — le domande di prova di evals/golden.jsonl
from functools import cache
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

GOLDEN = Path("evals/golden.jsonl")


class Turno(BaseModel):
    """Un turno precedente della conversazione: chi ha parlato, e che cosa ha detto."""

    ruolo: Literal["utente", "assistente"]
    testo: str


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
    # i turni che precedono la domanda: senza, una domanda come "e per le banche popolari?"
    # non dice di che cosa si parla
    storia: list[Turno] = Field(default_factory=list)

    @property
    def ha_un_chunk(self) -> bool:
        """Se il recupero si può misurare sulla domanda da sola: c'è una stringa attesa in un
        decreto preciso, e la domanda si capisce senza i turni precedenti.

        Le domande d'insieme (fonte "*") e quelle di astensione riguardano la generazione; le
        domande multi-turno si misurano a parte, con la storia e senza.
        """
        return self.ha_una_fonte and not self.storia

    @property
    def ha_una_fonte(self) -> bool:
        """C'è un chunk da trovare, con la storia o senza."""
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
