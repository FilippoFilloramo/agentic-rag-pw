# src/agents/registry.py — lo strumento: il contratto che il modello vede, e il codice che esegui tu
import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from src.llm.types import ToolSpec


@dataclass(frozen=True)
class Tool:
    """Uno strumento esposto al modello: contratto pubblico più implementazione."""

    name: str
    description: str  # l'unica cosa che il modello legge per decidere se usarlo
    args_model: type[BaseModel]
    run: Callable[[Any], Awaitable[str]]  # riceve un'istanza di args_model, già validata
    # le risposte che dicono «il dato non c'è»: nel log diventano result_kind="vuoto"
    senza_dati: frozenset[str] = frozenset()

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)


def impronta(valore: str) -> str:
    """Uguale per due valori uguali: nel log dice se un valore si ripete, non quale è."""
    return hashlib.sha256(valore.encode()).hexdigest()[:8]
