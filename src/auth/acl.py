# src/auth/acl.py — quali livelli di visibilità vede ciascun ruolo
import logging

log = logging.getLogger(__name__)

_PUBLIC: list[str] = ["public"]
_OPERATIVO: list[str] = ["public", "internal"]

_MATRICE: dict[str, list[str]] = {
    "admin": ["public", "internal", "risk_only", "compliance_only"],
    "compliance_lead": ["public", "internal", "compliance_only"],
    "risk_lead": ["public", "internal", "risk_only"],
    "operator": _OPERATIVO,
}


def visible_to(role: str) -> list[str]:
    """Livelli visibili al ruolo. Un ruolo non riconosciuto vede solo il pubblico, e si logga."""
    livelli = _MATRICE.get(role)
    if livelli is None:
        log.warning("ruolo_sconosciuto", extra={"role": role})
        return _PUBLIC
    return livelli

# Tutti i livelli, dal più aperto, e tutti i ruoli: servono alla regola dei nodi generati.
LIVELLI: tuple[str, ...] = tuple(_MATRICE["admin"])
RUOLI: tuple[str, ...] = tuple(_MATRICE)


def lettori(livello: str) -> frozenset[str]:
    """I ruoli che leggono un livello."""
    return frozenset(r for r in RUOLI if livello in _MATRICE[r])


def visibilita_ereditata(livelli: list[str]) -> str:
    """Il livello di un testo generato da chunk di livelli diversi: un riassunto, una frase.

    Chi legge il testo generato legge, in parte, tutti i chunk da cui viene. Quindi il testo
    può andare solo a chi li legge TUTTI: si sceglie un livello che leggono solo ruoli fra
    quelli, e fra i livelli possibili quello letto da più ruoli.
    Un riassunto di un chunk pubblico e di uno riservato è riservato.

    Se nessun livello basta (un figlio `risk_only` e uno `compliance_only`: li legge insieme
    solo `admin`, e nessun livello è solo suo) il testo non si può generare: chi costruisce
    l'albero deve raggruppare quei chunk separatamente.
    """
    distinti = set(livelli)
    comuni = frozenset.intersection(*(lettori(liv) for liv in distinti))
    possibili = [liv for liv in LIVELLI if lettori(liv) <= comuni]
    if not possibili:
        raise ValueError(
            f"nessun livello è leggibile solo da chi legge tutti questi: {sorted(distinti)}"
        )
    # a pari lettori, un livello dei figli; fra due livelli dei figli, il più restrittivo:
    # `internal` e `public` hanno oggi gli stessi lettori, ma un ruolo nuovo che legge solo il
    # pubblico non deve leggere un riassunto che contiene un chunk interno
    return max(possibili, key=lambda liv: (len(lettori(liv)), liv in distinti, LIVELLI.index(liv)))
