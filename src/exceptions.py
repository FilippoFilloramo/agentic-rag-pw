# src/exceptions.py — gli errori di dominio, e la natura di ognuno
class AppError(Exception):
    """Un errore previsto. Porta il suo codice di stato: lo decide chi conosce il guasto."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


class LLMProviderError(AppError):
    def __init__(self, provider: str, original: str) -> None:
        super().__init__(502, "LLM_PROVIDER_ERROR", f"Il fornitore {provider} non risponde")
        self.original = original  # per il log, non per il client


class RispostaNonRegistrataError(AppError):
    """In replay, la chiave chiesta non c'è fra gli artefatti: non si inventa una risposta."""

    def __init__(self, chiave: str) -> None:
        super().__init__(
            503,
            "RISPOSTA_NON_REGISTRATA",
            f"risposta non registrata per la chiave '{chiave}': configura un modello "
            "(LLM_PROVIDER=openai nel .env) oppure usa una domanda di evals/golden.jsonl",
        )
        self.chiave = chiave


class TettoSuperatoError(AppError):
    """Un comando chiederebbe più chiamate di MAX_CHIAMATE, o più spesa del budget."""

    def __init__(self, message: str) -> None:
        super().__init__(429, "TETTO_SUPERATO", message)


class DimensioneErrataError(AppError):
    """Vettori di una dimensione diversa da quella dichiarata, o da quella del database."""

    def __init__(self, message: str) -> None:
        super().__init__(500, "DIMENSIONE_ERRATA", message)
