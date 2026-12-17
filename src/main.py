# src/main.py — il servizio: la sonda, la busta degli errori, l'endpoint della domanda
import logging
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api import domanda
from src.config import settings
from src.exceptions import AppError
from src.types.error import ErrorResponse

logger = logging.getLogger(__name__)


class Modelli(BaseModel):
    """Con che cosa risponde il servizio. Della chiave, un sì o un no: mai il valore."""

    llm_provider: str
    llm_model: str
    embedder: str
    embedding_model: str
    embedding_dim: int
    chiave_openai: bool


class HealthResponse(BaseModel):
    status: str
    timestamp: str
    app_name: str
    environment: str
    modelli: Modelli


class JSONUtf8(JSONResponse):
    """JSON con il charset dichiarato. Senza, PowerShell 5.1 legge la risposta come ISO-8859-1
    e «può» diventa «puÃ²»: il servizio dice come ha codificato, invece di lasciarlo indovinare."""

    media_type = "application/json; charset=utf-8"


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="LipariBank, ufficio Compliance: domande sulla normativa, con le fonti.",
    default_response_class=JSONUtf8,
)


def _busta(
    req: Request, status: int, codice: str, messaggio: str, dettagli: list[str] | None = None
) -> dict[str, object]:
    """La forma unica di ogni errore: la stessa per il 401, il 422, il 503 e il 500."""
    return ErrorResponse(
        timestamp=datetime.now(UTC),
        status=status,
        error=codice,
        message=messaggio,
        path=req.url.path,
        details=dettagli,
    ).model_dump(mode="json")


@app.exception_handler(AppError)
async def handle_app_error(req: Request, exc: AppError) -> JSONUtf8:
    return JSONUtf8(
        status_code=exc.status_code,
        content=_busta(req, exc.status_code, exc.code, exc.message),
    )


CODICI_HTTP = {401: "UNAUTHORIZED", 403: "FORBIDDEN", 404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}


@app.exception_handler(StarletteHTTPException)
async def handle_http(req: Request, exc: StarletteHTTPException) -> JSONUtf8:
    # Gli header di chi l'ha sollevata restano: il 401 deve portare WWW-Authenticate
    return JSONUtf8(
        status_code=exc.status_code,
        headers=exc.headers,
        content=_busta(
            req, exc.status_code, CODICI_HTTP.get(exc.status_code, "HTTP_ERROR"), str(exc.detail)
        ),
    )


@app.exception_handler(RequestValidationError)
async def handle_validation(req: Request, exc: RequestValidationError) -> JSONUtf8:
    # Un dettaglio per campo, «dove: cosa». Il valore ricevuto non si rimanda indietro.
    dettagli = [
        f"{'.'.join(str(p) for p in e['loc'][1:]) or e['loc'][0]}: {e['msg']}" for e in exc.errors()
    ]
    return JSONUtf8(
        status_code=422,
        content=_busta(req, 422, "VALIDATION_ERROR", "La richiesta non è valida", dettagli),
    )


@app.exception_handler(Exception)
async def handle_unexpected(req: Request, exc: Exception) -> JSONUtf8:
    logger.exception("errore_non_gestito", extra={"path": req.url.path})  # il dettaglio nel log
    return JSONUtf8(status_code=500, content=_busta(req, 500, "INTERNAL_ERROR", "Errore inatteso"))


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="UP",
        timestamp=datetime.now(UTC).isoformat(),
        app_name=settings.app_name,
        environment=settings.environment,
        modelli=Modelli(
            llm_provider=settings.llm_provider,
            llm_model=settings.llm_model,
            embedder=settings.embedder,
            embedding_model=settings.embedding_model,
            embedding_dim=settings.embedding_dim,
            chiave_openai=bool(settings.openai_api_key),
        ),
    )


app.include_router(domanda.router)
