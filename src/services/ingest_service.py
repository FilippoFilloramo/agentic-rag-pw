# src/services/ingest_service.py — dagli articoli ai chunk di una vista dell'indice
import asyncio
import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date
from itertools import groupby
from typing import Any

from sqlalchemy import delete, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.db.models import Document, DocumentChunk
from src.exceptions import DimensioneErrataError
from src.lib.chunking import chunk_spans, chunk_text
from src.lib.corpus import e_abrogato, intestazione
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.replay import Provenienza, RigaArtefatto, RispostaRegistrata
from src.llm.types import LLMResponse, Message, impronta_messaggi


@dataclass
class Chunk:
    """Un chunk pronto per l'indice, prima dell'embedding."""

    id: str
    document_id: str | None  # vuoto per un riassunto, che viene da più articoli
    chunk_index: int
    vista: str
    content: str
    percorso: list[str]
    visibility: str
    metadata: dict[str, Any] = field(default_factory=dict)
    livello: int = 0  # il piano dell'albero RAPTOR: 0 le foglie, 1 e 2 i riassunti


def indicizzabile(doc: Document) -> bool:
    """Un articolo entra nell'indice se ha un testo e non è abrogato."""
    return bool(doc.testo.strip()) and not e_abrogato(doc.testo)


def chunks_fixed(documenti: list[Document], chunk_size: int, overlap: int) -> list[Chunk]:
    """La vista `fixed`: il testo continuo di ogni decreto, tagliato a lunghezza fissa.

    Gli articoli si mettono in fila, ognuno con la sua intestazione, e il chunking passa sopra i
    confini fra un articolo e l'altro: è il chunking che non guarda la struttura. Di ogni
    chunk si tiene l'articolo da cui comincia (per la citazione) e quelli che tocca.

    Un chunk non mette mai insieme livelli di visibilità diversi: il testo continuo si
    costruisce per decreto E per livello. Con il corpus di oggi, tutto pubblico, è un testo per
    decreto; con un documento riservato, il riservato non finisce dentro un chunk pubblico.
    """
    ordinati = sorted((d for d in documenti if indicizzabile(d)), key=lambda d: d.ordine)
    chunks: list[Chunk] = []
    contatori: dict[str, int] = {}
    for (sigla, livello), gruppo in groupby(ordinati, key=lambda d: (d.sigla, d.visibility)):
        articoli = list(gruppo)
        inizi: list[int] = []
        pezzi: list[str] = []
        posizione = 0
        for a in articoli:
            blocco = f"{intestazione(a.numero, a.rubrica)}\n{a.testo}\n\n"
            inizi.append(posizione)
            pezzi.append(blocco)
            posizione += len(blocco)
        testo = "".join(pezzi)
        for inizio, fine in chunk_spans(testo, chunk_size, overlap):
            primo = bisect.bisect_right(inizi, inizio) - 1
            ultimo = bisect.bisect_left(inizi, fine) - 1
            articolo = articoli[primo]
            n = contatori.get(sigla, 0)
            contatori[sigla] = n + 1
            chunks.append(
                Chunk(
                    id=f"fixed:{sigla}:{n:05d}",
                    document_id=articolo.id,
                    chunk_index=n,
                    vista="fixed",
                    content=testo[inizio:fine].strip(),
                    percorso=[*articolo.percorso, articolo.numero],
                    visibility=livello,
                    metadata={
                        "sigla": sigla,
                        "articolo": articolo.numero,
                        "articoli": [a.id for a in articoli[primo : ultimo + 1]],
                    },
                )
            )
    return chunks


# La vista gerarchica: un articolo è una foglia finché sta in FOGLIA_MASSIMA caratteri; oltre,
# si scende ai commi, e un comma troppo lungo si spezza dove il testo si spezza da sé.
FOGLIA_MASSIMA = 1500
MINIMO_FOGLIA = 60  # sotto, un pezzo non si recupera mai: si riattacca a quello prima
ELENCO = re.compile(r"(?=(?:^|\s)[a-z]{1,2}(?:-[a-z]+)?\)\s)")  # «a) ... b) ...»


def spezza_lungo(testo: str, chunk_size: int, overlap: int) -> list[str]:
    """Un comma più lungo di una foglia: prima le lettere di un elenco, poi le frasi, e solo
    come ultima scelta la lunghezza fissa, che è il chunking cieco che questa vista evita."""
    if len(testo) <= FOGLIA_MASSIMA:
        return [testo]
    pezzi = [p.strip() for p in ELENCO.split(testo) if p.strip()]
    if len(pezzi) < 2:
        pezzi = [p.strip() + "." for p in testo.split(". ") if p.strip()]
    uniti: list[str] = []
    for p in pezzi:
        if uniti and len(uniti[-1]) + len(p) + 1 <= FOGLIA_MASSIMA:
            uniti[-1] = f"{uniti[-1]} {p}"
        else:
            uniti += [p] if len(p) <= FOGLIA_MASSIMA else chunk_text(p, chunk_size, overlap)
    if len(uniti) > 1 and len(uniti[-1]) < MINIMO_FOGLIA:
        uniti[-2] = f"{uniti[-2]} {uniti.pop()}"
    return uniti


def chunks_hierarchical(
    documenti: list[Document], chunk_size: int, overlap: int
) -> list[Chunk]:
    """La vista `hierarchical`: il chunking segue articoli e commi, mai a cavallo di due.

    Ogni foglia porta la sua intestazione DENTRO il testo indicizzato: «TITOLO V > CAPO I >
    Art. 106. Albo degli intermediari finanziari > comma 2». Accanto, in una colonna, il numero
    dell'articolo non lo vedrebbero né il vettore né `testo_ricerca`, e una domanda che nomina
    l'articolo non troverebbe la cosa che nomina.
    """
    chunks: list[Chunk] = []
    contatori: dict[str, int] = {}
    for a in sorted((d for d in documenti if indicizzabile(d)), key=lambda d: d.ordine):
        if len(a.testo) <= FOGLIA_MASSIMA or not a.commi:
            foglie: list[tuple[list[str], str]] = [
                ([], p) for p in spezza_lungo(a.testo, chunk_size, overlap)
            ]
        else:
            foglie = [
                ([f"comma {c['numero'].rstrip('.')}" if c["numero"] else "comma unico"], p)
                for c in a.commi
                for p in spezza_lungo(f"{c['numero']} {c['testo']}".strip(), chunk_size, overlap)
            ]
        for etichetta, pezzo in foglie:
            percorso = [*a.percorso, intestazione(a.numero, a.rubrica), *etichetta]
            n = contatori.get(a.sigla, 0)
            contatori[a.sigla] = n + 1
            chunks.append(
                Chunk(
                    id=f"hierarchical:{a.sigla}:{n:05d}",
                    document_id=a.id,
                    chunk_index=n,
                    vista="hierarchical",
                    content=" > ".join(percorso) + "\n" + pezzo,
                    percorso=percorso,
                    visibility=a.visibility,
                    metadata={"sigla": a.sigla, "articolo": a.numero, "articoli": [a.id]},
                )
            )
    return chunks


PROMPT_CONTESTO = "frase_contesto_v1"


def chiave_contesto(fisso: Chunk) -> str:
    """La chiave stabile della frase: l'id del chunk fisso a cui sta davanti."""
    return f"frase_contesto:{fisso.id}"


def messaggi_contesto(
    prompt: str, fisso: Chunk, documenti: dict[str, Document]
) -> list[Message]:
    """Che cosa riceve il modello per situare un chunk: il decreto, le intestazioni degli
    articoli che il chunk tocca, e il chunk. Solo gli articoli del chunk: la frase
    non porta dentro testo di altri documenti, quindi può ereditarne la visibilità."""
    articoli = [documenti[i] for i in fisso.metadata["articoli"]]
    righe = "\n".join(
        " > ".join([*a.percorso, intestazione(a.numero, a.rubrica)]) for a in articoli
    )
    utente = f"DECRETO\n{articoli[0].documento}\n\nARTICOLI\n{righe}\n\nFRAMMENTO\n{fisso.content}"
    return [Message(role="system", content=prompt), Message(role="user", content=utente)]


async def chunks_contextual(
    fissi: list[Chunk], documenti: dict[str, Document], llm: LLMProvider, prompt: str
) -> list[tuple[Chunk, LLMResponse]]:
    """La vista `contextual`: gli STESSI chunk fissi, con una frase davanti.

    Lo stesso chunking del termine di paragone, perché un esperimento cambia una cosa sola: se
    cambiassero insieme il chunking e la frase, il numero non si saprebbe a chi attribuirlo. La
    frase viene dal modello, cercata per chiave: in replay da data/generati/frasi_contesto.jsonl.
    """
    limite = asyncio.Semaphore(8)  # con un modello vero, otto richieste insieme e non mille

    async def uno(f: Chunk) -> tuple[Chunk, LLMResponse]:
        async with limite:
            r = await llm.complete(
                messaggi_contesto(prompt, f, documenti), max_tokens=300, chiave=chiave_contesto(f)
            )
        frase = r.content.strip()
        nuovo = replace(
            f,
            id=f.id.replace("fixed:", "contextual:", 1),
            vista="contextual",
            content=f"{frase}\n{f.content}",
            metadata={**f.metadata, "frase": frase, "dal_chunk": f.id},
        )
        return nuovo, r

    return list(await asyncio.gather(*(uno(f) for f in fissi)))


def riga_frase(
    prompt: str, fisso: Chunk, documenti: dict[str, Document], r: LLMResponse, note: str = ""
) -> RigaArtefatto:
    """La frase come artefatto: la chiave, il testo, e la provenienza con i messaggi interi."""
    messaggi = messaggi_contesto(prompt, fisso, documenti)
    return RigaArtefatto(
        chiave=chiave_contesto(fisso),
        risposta=RispostaRegistrata(
            content=r.content.strip(),
            tokens_ingresso=r.tokens_ingresso,
            tokens_uscita=r.tokens_uscita,
        ),
        provenienza=Provenienza(
            modello=r.model,
            data=date.today(),
            prompt=PROMPT_CONTESTO,
            impronta_prompt=impronta_messaggi(messaggi),
            messaggi=messaggi,
            note=note,
        ),
    )


class IngestService:
    """Porta i chunk di una vista dentro l'indice: vettorizza a lotti, salva."""

    LOTTO = 256  # quanti chunk per giro di embedding e di scrittura

    def __init__(self, session: AsyncSession, embedder: Embedder) -> None:
        self.session = session
        self.embedder = embedder

    async def dimensione_nel_database(self) -> int:
        """La dimensione della colonna `embedding`, come l'ha creata la migrazione."""
        dim = await self.session.scalar(
            text(
                "SELECT atttypmod FROM pg_attribute "
                "WHERE attrelid = 'document_chunks'::regclass AND attname = 'embedding'"
            )
        )
        return int(dim or 0)

    async def controlla_dimensione(self) -> None:
        """Vettori da 1536 in una colonna da 384 non entrano: meglio dirlo prima di calcolarli."""
        nel_db = await self.dimensione_nel_database()
        if nel_db != self.embedder.dimensione:
            raise DimensioneErrataError(
                f"il database ha vettori da {nel_db}, l'embedder configurato "
                f"({self.embedder.modello}) da {self.embedder.dimensione}: controlla DATABASE_URL "
                "(rag per l'embedder locale, rag_openai per quello di OpenAI)"
            )

    async def scrivi_vista(
        self,
        vista: str,
        chunks: list[Chunk],
        avanzamento: Callable[[int, int], None] | None = None,
    ) -> int:
        """Sostituisce la vista: i chunk di prima si cancellano, nella stessa transazione.

        O la vista è nell'indice tutta, o resta quella di prima: un errore a metà non lascia un
        indice con metà dei chunk.
        """
        await self.session.execute(delete(DocumentChunk).where(DocumentChunk.vista == vista))
        for inizio in range(0, len(chunks), self.LOTTO):
            lotto = chunks[inizio : inizio + self.LOTTO]
            vettori = await self.embedder.embed([f.content for f in lotto])
            self.session.add_all(
                [
                    DocumentChunk(
                        id=f.id,
                        document_id=f.document_id,
                        chunk_index=f.chunk_index,
                        vista=f.vista,
                        livello=f.livello,
                        percorso=f.percorso,
                        content=f.content,
                        embedding=v,
                        chunk_metadata=f.metadata,
                        visibility=f.visibility,
                    )
                    for f, v in zip(lotto, vettori, strict=True)
                ]
            )
            await self.session.flush()
            if avanzamento is not None:
                avanzamento(inizio + len(lotto), len(chunks))
        await self.session.commit()
        return len(chunks)
