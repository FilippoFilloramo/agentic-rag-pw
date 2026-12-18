# src/services/autocorrezione.py — CRAG prima di generare, Self-RAG dopo, e un tetto ai tentativi
import hashlib
import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from src.lib.golden import normalizza, pertinente
from src.llm.client import LLMProvider
from src.llm.prompt import load_prompt
from src.llm.types import Message
from src.services.rag_service import RIFIUTO, messaggi_rag
from src.services.retrieval_service import RetrievalResult

MAX_TENTATIVI = 2  # il primo, e un ritentativo con la domanda riformulata
PROMPT_PERTINENZA = "crag_pertinenza_v1"
PROMPT_FONDATEZZA = "selfrag_fondatezza_v1"
PROMPT_RIFORMULA = "selfrag_riformula_v1"

Recupero = Callable[[str], Awaitable[list[RetrievalResult]]]
# Un rifiuto scritto con parole sue, non con la frase esatta: si conta a parte, perché il
# confronto per stringa da solo darebbe torto a chi si astiene con altre parole
RIFIUTO_A_PAROLE = re.compile(
    r"non (ho trovato|trovo|contiene|contengono|sono presenti|è possibile)"
    r"|non posso (rispondere|indicare)"
    r"|informazioni sufficienti|non (è|sono) (mai )?(indicat|menzionat|riportat|nominat|previst)"
    r"|non c['’]?è (alcun|nessun|una norma)|non ci sono|non fissano",
    re.IGNORECASE,
)
NEGAZIONE = re.compile(r"\b(?:non|né|mai|nessun\w*|alcun\w*)\b", re.IGNORECASE)
FRASI = re.compile(r"(?<=[.!?;])\s+")


def afferma(testo: str, assente: str) -> bool:
    """La risposta afferma ciò che il corpus non contiene: una sua frase lo dice, e non lo nega.
    «Nessuna norma riguarda le criptovalute» le nomina senza affermare niente su di loro."""
    return any(pertinente(f, assente) and not NEGAZIONE.search(f) for f in FRASI.split(testo))


def astensione_corretta(testo: str, astenuta: bool, assente: str | None) -> bool:
    """Il criterio delle domande la cui risposta il corpus non ha, senza un modello come giudice.

    La risposta è corretta se si astiene, con la frase o a parole sue, oppure se non afferma il
    contenuto che manca (il campo `assente` del golden set). Chi corregge la premessa sbagliata
    di una domanda («non c'è una soglia di 500 euro: la soglia è di 3.000») non si astiene, e
    risponde bene. Il criterio non premia una risposta che parla d'altro: la lascia passare.
    """
    if astenuta or RIFIUTO_A_PAROLE.search(testo):
        return True
    return bool(assente) and not afferma(testo, assente or "")


@dataclass
class Traccia:
    """Ciò che rende la difesa dimostrabile: senza, un rifiuto è una frase fortunata."""

    tentativi: int = 0
    domande_usate: list[str] = field(default_factory=list)
    chunks_recuperati: list[int] = field(default_factory=list)  # per tentativo
    chunks_tenuti: list[int] = field(default_factory=list)
    giudizi: list[list[bool]] = field(default_factory=list)  # di CRAG, chunk per chunk
    verdetti: list[dict[str, Any]] = field(default_factory=list)
    # "fondata" | "astenuta dal generatore" | "nessun chunk pertinente" | "non fondata"
    esito: str = ""

    @property
    def astenuta(self) -> bool:
        return self.esito != "fondata"


def righe_json(testo: str) -> list[dict[str, Any]]:
    """Le righe JSON dentro una risposta, ignorando il contorno: un modello che scrive «ecco:»
    prima del JSON è il caso normale, non un'eccezione."""
    fuori = []
    for riga in testo.splitlines():
        riga = riga.strip().strip("`")
        if riga.startswith("{") and riga.endswith("}"):
            try:
                valore = json.loads(riga)
            except json.JSONDecodeError:
                continue
            if isinstance(valore, dict):
                fuori.append(valore)
    return fuori


def numerati(chunks: list[RetrievalResult]) -> str:
    """I chunk con il loro numero: è il numero che il giudice rimanda indietro."""
    return "\n\n".join(
        f"PASSAGGIO {i} (decreto: {p.metadata.get('sigla', '?')}, "
        f"dall'articolo: {p.metadata.get('articolo', '?')})\n{p.content}"
        for i, p in enumerate(chunks, start=1)
    )


def _impronta(testo: str) -> str:
    return hashlib.sha256(normalizza(testo).encode()).hexdigest()[:8]


async def pertinenze(
    llm: LLMProvider, domanda: str, chunks: list[RetrievalResult], chiave: str
) -> list[bool]:
    """CRAG: un giudizio per chunk, in una chiamata sola.

    Per chunk e non per insieme: «questi cinque sono utili?» dà un sì quando uno solo lo è,
    e il filtro non filtra. Il valore predefinito è TENERE: una riga che il giudice non ha
    scritto non deve far sparire un chunk buono.
    """
    messaggi = [
        Message(role="system", content=load_prompt(PROMPT_PERTINENZA)),
        Message(role="user", content=f"DOMANDA\n{domanda}\n\nPASSAGGI\n{numerati(chunks)}"),
    ]
    r = await llm.complete(messaggi, max_tokens=300, chiave=chiave)
    detto = {d.get("n"): d.get("pertinente") for d in righe_json(r.content)}
    return [detto.get(i) is not False for i in range(1, len(chunks) + 1)]


async def fondatezza(
    llm: LLMProvider, domanda: str, risposta: str, chunks: list[RetrievalResult], chiave: str
) -> tuple[bool, str]:
    """Self-RAG: la risposta è sostenuta dai chunk? Un giudizio illeggibile vale «fondata»:
    un giudice che non risponde non può bocciare, e il fatto resta nel motivo."""
    messaggi = [
        Message(role="system", content=load_prompt(PROMPT_FONDATEZZA)),
        Message(
            role="user",
            content=f"DOMANDA\n{domanda}\n\nRISPOSTA\n{risposta}\n\nPASSAGGI\n{numerati(chunks)}",
        ),
    ]
    r = await llm.complete(messaggi, max_tokens=300, chiave=chiave)
    righe = righe_json(r.content)
    if not righe or not isinstance(righe[0].get("fondata"), bool):
        return True, "giudizio non leggibile"
    return bool(righe[0]["fondata"]), str(righe[0].get("motivo", ""))


async def riformula(llm: LLMProvider, domanda: str, motivo: str, chiave: str) -> str:
    """Il ritentativo è mirato: cambia la domanda con cui si cerca, non ripete la stessa."""
    messaggi = [
        Message(role="system", content=load_prompt(PROMPT_RIFORMULA)),
        Message(role="user", content=f"DOMANDA\n{domanda}\n\nMOTIVO\n{motivo}"),
    ]
    r = await llm.complete(messaggi, max_tokens=300, chiave=chiave)
    righe = [x.strip() for x in r.content.splitlines() if x.strip()]
    return righe[0] if righe else domanda


async def rispondi_con_controlli(
    domanda: str,
    recupera: Recupero,
    llm: LLMProvider,
    prompt: str,
    *,
    chiave_domanda: str,
    variante: str,
) -> tuple[str, Traccia]:
    """La risposta con i due controlli, e la sua traccia.

    Si recupera, CRAG scarta i chunk che non servono; se non ne resta nessuno ci si astiene
    senza generare. Si genera sui chunk tenuti; se il generatore si astiene, è un esito. Se
    no, Self-RAG giudica la risposta: fondata, la si consegna; non fondata, si riformula la
    domanda e si riprova, al più MAX_TENTATIVI volte in tutto, poi ci si astiene. La risposta
    risponde sempre alla domanda di chi ha chiesto: la riformulazione serve solo a cercare.

    Le chiavi: `chiave_domanda` è configurazione e domanda («contextual-lessicale-k5:L-01»),
    `variante` il prompt del generatore. Il giudizio di CRAG non dipende dal prompt del
    generatore, quindi la sua chiave non lo contiene: con due prompt, gli stessi chunk hanno
    lo stesso giudizio, e il confronto fra i due cambia una cosa sola.
    """
    traccia = Traccia()
    corrente = domanda
    for t in range(1, MAX_TENTATIVI + 1):
        traccia.tentativi = t
        traccia.domande_usate.append(corrente)
        chunks = await recupera(corrente)
        traccia.chunks_recuperati.append(len(chunks))
        giudizi = await pertinenze(
            llm, corrente, chunks, f"crag:{chiave_domanda}:{_impronta(corrente)}"
        )
        traccia.giudizi.append(giudizi)
        tenuti = [p for p, ok in zip(chunks, giudizi, strict=True) if ok]
        traccia.chunks_tenuti.append(len(tenuti))
        if not tenuti:
            traccia.esito = "nessun chunk pertinente"
            return RIFIUTO, traccia
        r = await llm.complete(
            messaggi_rag(prompt, domanda, tenuti),
            max_tokens=500,
            chiave=f"risposta_controllata:{variante}:{chiave_domanda}:t{t}",
        )
        if RIFIUTO in r.content:
            traccia.esito = "astenuta dal generatore"
            return r.content, traccia
        fondata, motivo = await fondatezza(
            llm, domanda, r.content, tenuti, f"fondatezza:{variante}:{chiave_domanda}:t{t}"
        )
        traccia.verdetti.append({"fondata": fondata, "motivo": motivo})
        if fondata:
            traccia.esito = "fondata"
            return r.content, traccia
        if t < MAX_TENTATIVI:
            corrente = await riformula(
                llm, domanda, motivo, f"riformula:{variante}:{chiave_domanda}:t{t}"
            )
    traccia.esito = "non fondata"
    return RIFIUTO, traccia
