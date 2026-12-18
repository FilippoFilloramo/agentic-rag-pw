# src/services/raptor.py — l'albero dei riassunti sopra le foglie, con i permessi ereditati
import asyncio
import hashlib
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.auth.acl import visibilita_ereditata
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.types import Message
from src.services.ingest_service import Chunk

FOGLIE_PER_GRAPPOLO = 20  # quanti nodi riassume, in media, un nodo del livello sopra
LIVELLI = 2  # le foglie, un livello di riassunti, e uno di riassunti dei riassunti
SEME = 20261126  # stesso seme e stesso ordine: stessi grappoli su ogni macchina
GIRI = 50
NEL_PROMPT = 14  # oltre, il modello smette di sintetizzare e comincia a elencare
TAGLIA = 900  # i caratteri di ogni nodo che entrano nel prompt
PROMPT_RIASSUNTO = "riassunto_raptor_v1"
MAX_TOKENS = 400
IN_PARALLELO = 8  # con un modello vero, otto richieste insieme e non cento


@dataclass
class Nodo:
    """Un nodo dell'albero, foglia o riassunto, come lo vede chi raggruppa."""

    id: str
    testo: str
    visibility: str
    vettore: NDArray[np.float64]


def kmeans(vettori: NDArray[np.float64], k: int) -> NDArray[np.intp]:
    """Il grappolo di ogni vettore. Deterministico: seme fisso, pareggi all'indice minore.

    Le distanze si calcolano come |x|² − 2·x·c + |c|², una matrice N × K. La forma ovvia,
    (x − c)² sommato sull'ultimo asse, passa da un intermedio N × K × D: con 2.244 foglie,
    112 centri e vettori da 1.536 sono tre gigabyte, a ogni giro.
    """
    rng = np.random.default_rng(SEME)
    centri = vettori[rng.choice(len(vettori), size=k, replace=False)].copy()
    norme = (vettori * vettori).sum(axis=1)
    etichette = np.full(len(vettori), -1, dtype=np.intp)
    for _ in range(GIRI):
        distanze = norme[:, None] - 2.0 * (vettori @ centri.T) + (centri * centri).sum(axis=1)
        nuove = distanze.argmin(axis=1)
        if (nuove == etichette).all():
            break
        etichette = nuove
        for g in range(k):
            dentro = vettori[etichette == g]
            if len(dentro):  # un grappolo rimasto vuoto tiene il suo centro
                centri[g] = dentro.mean(axis=0)
    return etichette


def raggruppa(nodi: list[Nodo]) -> list[list[Nodo]]:
    """I grappoli di un livello, ognuno ordinato per id, e in ordine del primo id.

    I nodi arrivano ordinati per id: lo stesso ordine dà la stessa scelta dei centri iniziali.
    """
    k = max(2, len(nodi) // FOGLIE_PER_GRAPPOLO)
    etichette = kmeans(np.stack([n.vettore for n in nodi]), k)
    gruppi = [[n for n, e in zip(nodi, etichette, strict=True) if e == g] for g in range(k)]
    return sorted((sorted(g, key=lambda n: n.id) for g in gruppi if g), key=lambda g: g[0].id)


def impronta_membri(membri: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(membri)).encode()).hexdigest()


def chiave_riassunto(membri: list[str]) -> str:
    """La chiave stabile del riassunto: l'insieme dei suoi membri, non il testo del prompt.

    Due costruzioni che fanno gli stessi grappoli trovano gli stessi riassunti; un grappolo
    diverso, anche di un solo membro, è un riassunto diverso, e il replay lo dice.
    """
    return f"riassunto:{impronta_membri(membri)[:16]}"


def messaggi_riassunto(prompt: str, gruppo: list[Nodo]) -> list[Message]:
    """Al più NEL_PROMPT membri, presi a intervalli regolari lungo il grappolo ordinato."""
    passo = max(1, -(-len(gruppo) // NEL_PROMPT))
    scelti = gruppo[::passo][:NEL_PROMPT]
    utente = "PASSAGGI\n" + "\n---\n".join(n.testo[:TAGLIA] for n in scelti)
    return [Message(role="system", content=prompt), Message(role="user", content=utente)]


async def riassumi(
    llm: LLMProvider, prompt: str, gruppo: list[Nodo], livello: int
) -> tuple[Chunk, bool]:
    """Il nodo che riassume un grappolo. La sua visibilità è quella ereditata da TUTTI i
    membri, anche da quelli che non entrano nel prompt: il riassunto li rappresenta tutti.
    Con il nodo torna se il riassunto registrato era stato scritto su messaggi diversi."""
    membri = [n.id for n in gruppo]
    r = await llm.complete(
        messaggi_riassunto(prompt, gruppo), max_tokens=MAX_TOKENS, chiave=chiave_riassunto(membri)
    )
    nodo = Chunk(
        id=f"raptor:L{livello}:{impronta_membri(membri)[:12]}",
        document_id=None,
        chunk_index=0,
        vista="raptor",
        content=r.content.strip(),
        percorso=[],
        visibility=visibilita_ereditata([n.visibility for n in gruppo]),
        metadata={"livello": livello, "membri": membri},
        livello=livello,
    )
    return nodo, r.contesto_cambiato


async def costruisci_albero(
    foglie: list[Nodo], llm: LLMProvider, embedder: Embedder, prompt: str
) -> tuple[list[Chunk], int]:
    """I riassunti, livello per livello: si raggruppa, si riassume, si vettorizza il riassunto
    per raggruppare il livello sopra. Le foglie restano nella loro vista: qui solo i nodi nuovi,
    e quanti riassunti registrati venivano da messaggi diversi da quelli di oggi."""
    limite = asyncio.Semaphore(IN_PARALLELO)

    async def uno(gruppo: list[Nodo], livello: int) -> tuple[Chunk, bool]:
        async with limite:
            return await riassumi(llm, prompt, gruppo, livello)

    nodi: list[Chunk] = []
    cambiati = 0
    correnti = sorted(foglie, key=lambda n: n.id)
    for livello in range(1, LIVELLI + 1):
        gruppi = raggruppa(correnti)
        esiti = await asyncio.gather(*(uno(g, livello) for g in gruppi))
        nuovi = [f for f, _ in esiti]
        cambiati += sum(c for _, c in esiti)
        for i, f in enumerate(nuovi):
            f.chunk_index = len(nodi) + i
        vettori = await embedder.embed([f.content for f in nuovi])
        correnti = sorted(
            (
                Nodo(f.id, f.content, f.visibility, np.asarray(v, dtype=np.float64))
                for f, v in zip(nuovi, vettori, strict=True)
            ),
            key=lambda n: n.id,
        )
        nodi += nuovi
    return nodi, cambiati
