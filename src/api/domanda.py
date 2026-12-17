# src/api/domanda.py — l'unico endpoint: una domanda, la risposta con le fonti e la configurazione
from typing import Annotated

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth.deps import UserContext, get_current_user
from src.config import settings
from src.db.session import get_db
from src.llm.client import LLMProvider
from src.llm.embedding import Embedder
from src.llm.factory import get_embedder, get_llm_provider
from src.llm.prompt import load_prompt
from src.services.rag_config import RAGConfig
from src.services.rag_service import PROMPT_SISTEMA, RAGService
from src.services.retrieval_service import RetrievalService
from src.types.domanda import ConfigurazioneUsata, DomandaRequest, DomandaResponse, Registrazione

router = APIRouter(tags=["Domanda"])
PROMPT = load_prompt(PROMPT_SISTEMA)
# La configurazione del servizio è quella di partenza, con il k del .env. Il ruolo non ne fa
# parte: arriva dal token, e nessun campo della richiesta lo può cambiare.
CONFIG = RAGConfig(k=settings.top_k)


def get_rag_service(
    session: Annotated[AsyncSession, Depends(get_db)],
    embedder: Annotated[Embedder, Depends(get_embedder)],
    llm: Annotated[LLMProvider, Depends(get_llm_provider)],
) -> RAGService:
    return RAGService(
        RetrievalService(session),
        embedder,
        llm,
        PROMPT,
        config=CONFIG,
        soglia=settings.soglia_similarita,
    )


@router.post("/domanda", response_model=DomandaResponse)
async def domanda(
    req: DomandaRequest,
    user: Annotated[UserContext, Depends(get_current_user)],  # il ruolo: dal token verificato
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> DomandaResponse:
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
        configurazione=ConfigurazioneUsata(
            ruolo=user.role,
            vista=CONFIG.vista,
            ricerca=CONFIG.recupero,
            top_k=CONFIG.k,
            soglia_similarita=settings.soglia_similarita,
            embedder=settings.embedder,
            embedding_model=settings.embedding_model,
            llm_provider=settings.llm_provider,
            llm_model=settings.llm_model,
        ),
        tokens=esito.tokens,
        costo_usd=float(esito.costo_usd),
        registrazione=registrazione,
    )
