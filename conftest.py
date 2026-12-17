# conftest.py — nella radice: l'ambiente dei test, prima che qualcosa importi src
import os
from collections.abc import Iterator

import pytest
from alembic.config import Config
from dotenv import dotenv_values

from alembic import command

# I test parlano con un database vero: quello di test, mai quello di sviluppo. Qui non c'è
# setdefault: un DATABASE_URL rimasto nell'ambiente porterebbe i test a svuotare il database su
# cui lavori. L'indirizzo viene da TEST_DATABASE_URL (ambiente, poi .env), o è quello del Compose.
os.environ["DATABASE_URL"] = (
    os.environ.get("TEST_DATABASE_URL")
    or dotenv_values(".env").get("TEST_DATABASE_URL")
    or "postgresql+asyncpg://rag:rag@localhost:55433/rag_test"
)
os.environ["JWT_SECRET"] = "segreto-dei-test-lungo-almeno-trentadue-caratteri"
# Il flusso dei test è quello offline, qualunque cosa dica il tuo .env: replay ed embedder locale,
# con la sua dimensione. E una chiave finta, anche qui senza setdefault: un test che dimentica il
# suo finto e chiama OpenAI riceve un 401, che si vede, invece di una fattura, che no.
os.environ["LLM_PROVIDER"] = "replay"
os.environ["EMBEDDER"] = "locale"
os.environ["EMBEDDING_MODEL"] = ""
os.environ["EMBEDDING_DIM"] = "0"
os.environ["OPENAI_API_KEY"] = "sk-test-mai-valida"
os.environ["OPENAI_BASE_URL"] = ""
os.environ["MAX_CHIAMATE"] = "200"


@pytest.fixture(scope="session", autouse=True)
def schema() -> Iterator[None]:
    """Lo schema del database di test, dalla migrazione e da zero: come lo avrà chi clona."""
    cfg = Config("alembic.ini")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "head")
    yield
