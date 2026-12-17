# src/auth/deps.py — chi sta chiedendo, e con quale ruolo: dal token, e da nient'altro
from typing import Annotated

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from src.auth.tokens import decode_token

# auto_error=False: senza intestazione FastAPI risponderebbe 403; «non so chi sei» è un 401
bearer = HTTPBearer(auto_error=False)


class UserContext(BaseModel):
    username: str
    role: str


def _non_autenticato(motivo: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=motivo,
        headers={"WWW-Authenticate": "Bearer"},
    )


async def get_current_user(
    credenziali: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> UserContext:
    """Il ruolo viene dal token verificato. Non da un parametro, non dal corpo, non dal modello:
    sono tutte cose che chi chiama può scrivere come vuole."""
    if credenziali is None:
        raise _non_autenticato("Serve un token")
    payload = decode_token(credenziali.credentials)
    username, role = payload.get("sub"), payload.get("role")
    if not isinstance(username, str) or not isinstance(role, str):
        raise _non_autenticato("Token senza utente o senza ruolo")
    return UserContext(username=username, role=role)
