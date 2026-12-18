# src/api/domanda.py — l'unico endpoint: una domanda, la risposta con le fonti e la configurazione
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.agents.rag_agente import rispondi_con_agente
from src.auth.deps import UserContext, get_current_user
from src.config import settings
from src.db.session import get_db
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.factory import get_embedder, get_llm_provider
from src.llm.prompt import load_prompt
from src.observability.cost_tracker import Listino
from src.services.rag_config import RAGConfig
from src.services.rag_service import MIGLIORE, PROMPT_SISTEMA, RAGService
from src.services.retrieval_service import RetrievalService
from src.types.domanda import (
    ConfigurazioneUsata,
    DomandaRequest,
    DomandaResponse,
    Fonte,
    Registrazione,
)

router = APIRouter(tags=["Domanda"])
PROMPT = load_prompt(PROMPT_SISTEMA)
# Le configurazioni del servizio, con il k del .env. Il ruolo non ne fa parte: arriva dal
# token, e nessun campo della richiesta lo può cambiare, nemmeno quando decide l'agente.
CONFIG = RAGConfig(k=settings.top_k)
CONFIGURAZIONI = {"partenza": CONFIG, "migliore": MIGLIORE.model_copy(update={"k": settings.top_k})}


def configurazione_usata(user: UserContext, modalita: str, cfg: RAGConfig) -> ConfigurazioneUsata:
    return ConfigurazioneUsata(
        ruolo=user.role,
        modalita=modalita,
        vista=cfg.vista,
        ricerca=cfg.recupero,
        top_k=cfg.k,
        soglia_similarita=settings.soglia_similarita,
        embedder=settings.embedder,
        embedding_model=settings.embedding_model,
        llm_provider=settings.llm_provider,
        llm_model=settings.llm_model,
    )


@router.post("/domanda", response_model=DomandaResponse)
async def domanda(
    req: DomandaRequest,
    user: Annotated[UserContext, Depends(get_current_user)],  # il ruolo: dal token verificato
    session: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    llm: Annotated[LLMProvider, Depends(get_llm_provider)],
) -> DomandaResponse:
    if req.modalita == "agente":
        return await _con_agente(req, user, session, embedder, llm)
    cfg = CONFIGURAZIONI[req.modalita]
    service = RAGService(
        RetrievalService(session),
        embedder,
        llm,
        PROMPT,
        config=cfg,
        soglia=settings.soglia_similarita,
    )
    esito = await service.rispondi(req.domanda, user)
    registrazione = None
    if esito.provenienza is not None:
        registrazione = Registrazione(
            modello=esito.provenienza["modello"],
            data=esito.provenienza["data"],
            prompt=esito.provenienza["prompt"],
            contesto_cambiato=esito.contesto_cambiato,
        )
    return DomandaResponse(
        risposta=esito.risposta,
        fonti=esito.fonti,
        astenuta=esito.astenuta,
        configurazione=configurazione_usata(user, req.modalita, cfg),
        tokens=esito.tokens,
        costo_usd=float(esito.costo_usd),
        registrazione=registrazione,
    )


async def _con_agente(
    req: DomandaRequest,
    user: UserContext,
    session: AsyncSession,
    embedder: Embedder,
    llm: LLMProvider,
) -> DomandaResponse:
    """L'agente con il ruolo del token: lo strumento `cerca` è costruito per quel ruolo, e il
    tetto e il budget li fissa la configurazione, non il modello né chi chiede."""
    esito = await rispondi_con_agente(
        req.domanda,
        user.role,
        servizio=RetrievalService(session),
        embedder=embedder,
        llm=llm,
        soglia=settings.soglia_similarita,
        max_passi=settings.agente_max_passi,
        budget_usd=settings.agente_budget_usd,
        listino=Listino.da(settings),
    )
    dal_replay = settings.llm_provider == "replay"
    configurazione = configurazione_usata(user, "agente", RAGConfig()).model_copy(
        update={
            "vista": "agente",
            "ricerca": "agente",
            "passi": esito.passi,
            "uscita": esito.uscita,
            "ricerche": [{"domanda": r.domanda, "vista": r.vista} for r in esito.ricerche],
        }
    )
    return DomandaResponse(
        risposta=esito.risposta,
        fonti=[
            Fonte(
                chunk_id=p.chunk_id,
                document_id=p.document_id,
                articolo=p.metadata.get("articolo"),
                estratto=p.content[:200],
                similarita=round(p.similarity, 4),
            )
            for p in esito.fonti
        ],
        astenuta=esito.astenuta,
        configurazione=configurazione,
        # in replay non si spende niente: il costo a listino è servito al budget, non è una spesa
        tokens=0 if dal_replay else esito.tokens_ingresso + esito.tokens_uscita,
        costo_usd=0.0 if dal_replay else float(esito.costo_usd),
    )
