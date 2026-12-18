# src/services/trasformazioni.py — la domanda, prima di cercarla
import hashlib
import re

from src.lib.golden import Turno, id_della_domanda, normalizza
from src.llm.client import LLMProvider
from src.llm.prompt import load_prompt
from src.llm.types import Message
from src.services.rag_config import Trasformazione

# Un prompt per tecnica, versionato in src/llm/prompts/: la provenienza di ogni testo generato
# dice quale.
TECNICHE = ("riscrittura", "multiquery", "hyde", "stepback")
PROMPT = {t: f"trasformazione_{t}_v1" for t in TECNICHE}
# Multi-query e step-back AGGIUNGONO formulazioni alla domanda: si cerca con tutte, e le
# classifiche si fondono per posizione. Riscrittura e HyDE la SOSTITUISCONO nel ramo vettoriale.
CON_ORIGINALE = frozenset({"multiquery", "stepback"})
QUANTE = {"multiquery": 3}  # le altre: una
# il tetto in uscita per ogni testo atteso: largo, perché nei modelli che ragionano conta anche
# il ragionamento, e un tetto stretto restituisce una risposta vuota
MAX_TOKENS = 300
ELENCO = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
# Estensione G2: la regola dichiarata per cui una domanda non ha bisogno di trasformazione.
# Non guarda il golden set: la domanda si salta se cita già un articolo, oppure se usa almeno
# due termini del lessico tecnico bancario/normativo. Con una storia la trasformazione serve
# sempre (solo la riscrittura può sciogliere i rimandi ai turni precedenti).
ARTICOLO = re.compile(r"\b(?:art\.?|articolo)\s+\d+", re.IGNORECASE)
TERMINI_TECNICI = frozenset(
    "autorizzazione revoca sanzione divieto obbligo soglia limite contante trasferimento "
    "soci banca bancaria decreto decreto-legge articolo comma vigilanza iscrizione albo "
    "patrimonio fondi proprio requisiti partecipazione qualificata intermediario "
    "finanziario credito consumo trasparenza interessi commissioni garanzia fideiussione "
    "pagamento pagamenti servizi carta conto deposito mutuo finanziamento".split()
)


def domanda_gia_normativa(domanda: str) -> bool:
    """Se la domanda è già formulata con il lessico della norma o cita un articolo."""
    if ARTICOLO.search(domanda):
        return True
    parole = set(re.findall(r"\w+", normalizza(domanda)))
    return len(parole & TERMINI_TECNICI) >= 2


def serve_trasformazione(
    tecnica: Trasformazione, domanda: str, storia: list[Turno], condizionale: bool
) -> bool:
    """Se la tecnica va chiamata sul modello: sempre, meno che la regola condizionale dica no."""
    if tecnica == "nessuna":
        return False
    if not condizionale:
        return True
    if storia:
        return True
    return not domanda_gia_normativa(domanda)


def chiave_trasformazione(tecnica: str, domanda: str, storia: list[Turno]) -> str:
    """La chiave stabile: tecnica e id della domanda nel golden set, se c'è.

    Fuori dal golden set, un'impronta della domanda e della storia. Mai il testo del prompt:
    cambiarlo di una virgola farebbe mancare la trasformazione registrata senza dire perché.
    """
    id_caso = id_della_domanda(domanda)
    if id_caso is None:
        testo = " | ".join([*(t.testo for t in storia), domanda])
        id_caso = "domanda-" + hashlib.sha256(normalizza(testo).encode()).hexdigest()[:12]
    return f"trasformazione:{tecnica}:{id_caso}"


def messaggi_trasformazione(tecnica: str, domanda: str, storia: list[Turno]) -> list[Message]:
    """Che cosa riceve il modello. La storia la vede solo la riscrittura: è la tecnica che
    rende autonoma una domanda che da sola non si capisce ("e per le banche popolari?")."""
    utente = f"DOMANDA\n{domanda}"
    if tecnica == "riscrittura" and storia:
        turni = "\n".join(f"{t.ruolo}: {t.testo}" for t in storia)
        utente = f"TURNI PRECEDENTI\n{turni}\n\n{utente}"
    return [
        Message(role="system", content=load_prompt(PROMPT[tecnica])),
        Message(role="user", content=utente),
    ]


def righe_utili(testo: str) -> list[str]:
    """Le righe della risposta, senza i numeri o i trattini di un elenco e senza virgolette."""
    righe = (ELENCO.sub("", r).strip().strip('"' + "'" + '“”‘’«»') for r in testo.splitlines())
    return [r for r in righe if r]


async def testi_di_ricerca(
    tecnica: Trasformazione, domanda: str, storia: list[Turno], llm: LLMProvider
) -> list[str]:
    """I testi con cui il ramo vettoriale cercherà: la domanda, o ciò che la tecnica ne fa.

    Se il modello non restituisce niente di utile si cerca con la domanda: una riga misurata
    senza trasformazione è meglio di una riga che sparisce.
    """
    if tecnica == "nessuna":
        return [domanda]
    quante = QUANTE.get(tecnica, 1)
    r = await llm.complete(
        messaggi_trasformazione(tecnica, domanda, storia),
        max_tokens=MAX_TOKENS * quante,
        chiave=chiave_trasformazione(tecnica, domanda, storia),
    )
    testi = righe_utili(r.content)[:quante] or [domanda]
    return [domanda, *testi] if tecnica in CON_ORIGINALE else testi


def testo_del_lessicale(
    tecnica: Trasformazione, domanda: str, storia: list[Turno], ricerche: list[str]
) -> str:
    """Il testo su cui cerca il ramo lessicale: la domanda di chi chiede.

    Di regola è la domanda così come l'ha scritta, perché una riformulazione può perdere i
    codici e i nomi che l'utente ha scritto. Ma una domanda con una storia, da sola, non dice di
    che cosa si parla ("e per una banca popolare?"): lì la domanda di chi chiede è la riscritta,
    che porta dentro i turni precedenti. Solo la riscrittura vede la storia, quindi solo lei
    sposta il lessicale.
    """
    if storia and tecnica == "riscrittura" and ricerche:
        return ricerche[0]
    return domanda
