# src/observability/cost_tracker.py — quanto costa, quante chiamate, e il tetto prima di spendere
import math
from dataclasses import dataclass
from decimal import Decimal

from src.config import Settings
from src.exceptions import TettoSuperatoError

MILIONE = Decimal(1_000_000)
# Per la stima, prima di chiamare: un token vale circa quattro caratteri. È un'approssimazione
# dichiarata, che sbaglia per difetto sull'italiano; il costo vero lo dice il consumo che il
# fornitore restituisce a ogni risposta.
CARATTERI_PER_TOKEN = 4


@dataclass(frozen=True)
class Listino:
    """I prezzi della configurazione, in dollari per milione di token."""

    ingresso_1m: Decimal
    uscita_1m: Decimal
    embedding_1m: Decimal

    @classmethod
    def da(cls, s: Settings) -> "Listino":
        return cls(s.prezzo_ingresso_usd_1m, s.prezzo_uscita_usd_1m, s.prezzo_embedding_usd_1m)

    def generazione(self, tokens_ingresso: int, tokens_uscita: int) -> Decimal:
        return (tokens_ingresso * self.ingresso_1m + tokens_uscita * self.uscita_1m) / MILIONE

    def embedding(self, tokens: int) -> Decimal:
        return tokens * self.embedding_1m / MILIONE


def tokens_stimati(caratteri: int) -> int:
    return math.ceil(caratteri / CARATTERI_PER_TOKEN)


@dataclass
class Stima:
    """Il conto prima di lanciare: quante chiamate, quanti token, quanto."""

    chiamate: int
    tokens_ingresso: int
    tokens_uscita: int
    costo_usd: Decimal

    def __add__(self, altra: "Stima") -> "Stima":
        return Stima(
            self.chiamate + altra.chiamate,
            self.tokens_ingresso + altra.tokens_ingresso,
            self.tokens_uscita + altra.tokens_uscita,
            self.costo_usd + altra.costo_usd,
        )

    def righe(self, cosa: str) -> str:
        return (
            f"stima per {cosa}: {self.chiamate} chiamate al modello, "
            f"~{_migliaia(self.tokens_ingresso)} token in ingresso e "
            f"~{_migliaia(self.tokens_uscita)} in uscita, "
            f"costo atteso ~{self.costo_usd:.4f} USD (prezzi dalla configurazione)"
        )


def _migliaia(n: int) -> str:
    return f"{n:,}".replace(",", ".")


class CostTracker:
    """Il contatore di un comando o di una richiesta: chiamate fatte, token, spesa.

    Il budget del fornitore non ferma la spesa in tempo: questo sì, perché si consulta PRIMA di
    ogni chiamata. Dopo, la spesa è già fatta.
    """

    def __init__(self, max_chiamate: int, tetto_usd: Decimal | None = None) -> None:
        self.max_chiamate = max_chiamate
        self.tetto_usd = tetto_usd
        self.chiamate = 0
        self.tokens = 0
        self.speso_usd = Decimal("0")

    def verifica(self, quante: int = 1) -> None:
        """Da chiamare PRIMA del modello. Alza TettoSuperatoError se la prossima chiamata sfora."""
        if self.chiamate + quante > self.max_chiamate:
            raise TettoSuperatoError(
                f"MAX_CHIAMATE={self.max_chiamate}: già fatte {self.chiamate}, ne servirebbero "
                f"altre {quante}. Alza il tetto nel .env, o riduci il lavoro (--campione)."
            )
        if self.tetto_usd is not None and self.speso_usd >= self.tetto_usd:
            raise TettoSuperatoError(
                f"spesi {self.speso_usd:.4f} USD su un tetto di {self.tetto_usd}"
            )

    def registra(self, tokens: int, costo_usd: Decimal) -> None:
        self.chiamate += 1
        self.tokens += tokens
        self.speso_usd += costo_usd

    def controlla_piano(self, stima: Stima) -> None:
        """Un comando che sa già quante chiamate farà si ferma prima della prima, non a metà."""
        if stima.chiamate > self.max_chiamate:
            raise TettoSuperatoError(
                f"servono {stima.chiamate} chiamate e MAX_CHIAMATE è {self.max_chiamate}: "
                "alza il tetto nel .env, o riduci il lavoro (--campione)."
            )
