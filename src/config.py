# src/config.py â€” la configurazione: il solo posto dove stanno modelli, prezzi, tetti e chunking
import re
import sys
from decimal import Decimal
from typing import Literal, Self

from pydantic import Field, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

# I due embedder che il progetto conosce, con la dimensione dei loro vettori. Servono a due
# cose: riempire EMBEDDING_MODEL ed EMBEDDING_DIM quando il .env li lascia vuoti, e rifiutare
# all'avvio una coppia modello/dimensione che non torna, prima che arrivi al database.
EMBEDDER_NOTI: dict[str, tuple[str, int]] = {
    "locale": ("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", 384),
    "openai": ("text-embedding-3-small", 1536),
}


class Settings(BaseSettings):
    """La configurazione del progetto, letta dall'ambiente e dal file `.env`."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "LipariBank Compliance RAG"
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False

    # obbligatorie, e non vuote: una riga Â«DATABASE_URL=Â» nel .env non basta a far partire.
    # La description Ã¨ quella che legge chi avvia, quando la variabile manca.
    database_url: str = Field(
        min_length=1,
        description="la stringa di connessione, postgresql+asyncpg://rag:rag@localhost:55433/rag",
    )
    jwt_secret: str = Field(
        min_length=32,  # HS256 vuole una chiave di almeno 256 bit
        description="un segreto di almeno 32 caratteri: "
        'uv run python -c "import secrets; print(secrets.token_urlsafe(48))"',
    )

    # ---- il modello che genera. Â«replayÂ» legge le risposte registrate in data/generati/
    llm_provider: Literal["replay", "openai"] = "replay"
    llm_model: str = "gpt-6-luna"
    openai_api_key: str = ""
    # un server compatibile con l'API di OpenAI al posto di OpenAI (il kit senza chiave)
    openai_base_url: str | None = None
    # Il listino, in dollari per milione di token, come lo pubblica il fornitore. Sta qui e non
    # nel codice: cambiare modello vuol dire cambiare queste righe, e --stima le usa.
    prezzo_ingresso_usd_1m: Decimal = Decimal("0.10")
    prezzo_uscita_usd_1m: Decimal = Decimal("0.50")
    prezzo_embedding_usd_1m: Decimal = Decimal("0.02")

    # ---- il modello che vettorizza. Cambiarlo vuol dire ricostruire l'indice, in un database
    # creato con la sua dimensione: i vettori di due modelli non stanno nella stessa colonna
    embedder: Literal["locale", "openai"] = "locale"
    embedding_model: str = ""  # vuoto: quello dell'embedder scelto, da EMBEDDER_NOTI
    embedding_dim: int = 0  # 0: quella del modello scelto
    fastembed_cache_path: str | None = None  # dove si scarica il modello locale
    # il cross-encoder del rerank, locale come l'embedder; si scarica solo se una configurazione
    # lo chiede (circa 1,1 GB)
    reranker_model: str = "jinaai/jina-reranker-v2-base-multilingual"

    # ---- i tetti: ogni comando che chiama un modello si ferma prima di superarli
    max_chiamate: int = Field(default=200, ge=1)
    agente_max_passi: int = Field(default=6, ge=1)
    agente_budget_usd: Decimal = Decimal("0.05")

    # ---- il RAG di partenza. Il chunking si dichiara qui e solo qui: ogni conteggio di
    # chunk, ogni tabella e ogni artefatto registrato discendono da questi due numeri
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    top_k: int = Field(default=5, ge=1)
    # Sotto questa similaritÃ  un chunk non entra nel contesto; se non ne resta nessuno, il
    # modello non si chiama. Con l'embedder locale nessuna domanda del golden set ci finisce
    # sotto, nemmeno quelle la cui risposta non Ã¨ nel corpus: qui la soglia da sola non basta
    # ad astenersi. E non Ã¨ un numero universale: dipende dall'embedder.
    soglia_similarita: float = 0.25
    dati_generati: str = "data/generati"

    @model_validator(mode="after")
    def _completa_e_controlla(self) -> Self:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP deve essere minore di CHUNK_SIZE")
        # Â«OPENAI_BASE_URL=Â» nel .env vale come assente, e cosÃ¬ la cartella del modello
        self.openai_base_url = self.openai_base_url or None
        self.fastembed_cache_path = self.fastembed_cache_path or None
        if not self.embedding_model:
            self.embedding_model = EMBEDDER_NOTI[self.embedder][0]
        noti = {m: (e, d) for e, (m, d) in EMBEDDER_NOTI.items()}
        if self.embedding_model in noti:
            embedder_giusto, dim_giusta = noti[self.embedding_model]
            if embedder_giusto != self.embedder:
                raise ValueError(
                    f"EMBEDDING_MODEL={self.embedding_model} va con EMBEDDER={embedder_giusto}, "
                    f"non con EMBEDDER={self.embedder}"
                )
            if self.embedding_dim == 0:
                self.embedding_dim = dim_giusta
            elif self.embedding_dim != dim_giusta:
                raise ValueError(
                    f"EMBEDDING_DIM={self.embedding_dim}, ma {self.embedding_model} "
                    f"produce vettori da {dim_giusta}"
                )
        elif self.embedding_dim <= 0:
            raise ValueError(
                f"EMBEDDING_DIM: per un modello che il progetto non conosce "
                f"({self.embedding_model}) la dimensione va dichiarata"
            )
        return self


def spiega(errore: ValidationError) -> str:
    """Da un errore di validazione al messaggio per chi avvia: quale variabile, cosa ci va, dove."""
    righe = ["Configurazione non valida: il progetto non parte."]
    for e in errore.errors():
        if not e["loc"]:  # un controllo fra piÃ¹ variabili: il messaggio dice giÃ  quali
            righe.append(f"  - {str(e['msg']).removeprefix('Value error, ')}")
            continue
        campo = str(e["loc"][0])
        info = Settings.model_fields.get(campo)
        stato = "manca" if e["type"] == "missing" else f"valore non valido ({e['msg']})"
        cosa = f" Ci va {info.description}." if info and info.description else ""
        righe.append(f"  - {campo.upper()}: {stato}.{cosa}")
    righe.append("Si scrive nel file .env (l'elenco completo sta in .env.example) o nell'ambiente.")
    return "\n".join(righe)


def carica() -> Settings:
    try:
        return Settings()
    except ValidationError as e:
        # SystemExit con un testo: il messaggio va su stderr e il processo esce con codice 1,
        # senza un traceback che parla d'altro
        sys.exit(spiega(e))
    except SettingsError as e:
        # un valore che non si riesce nemmeno a leggere
        trovato = re.search(r'field "(\w+)"', str(e))
        nome = trovato.group(1).upper() if trovato else "una variabile"
        sys.exit(f"Configurazione non valida: il progetto non parte.\n  - {nome}: non leggibile.")


settings = carica()  # qui, in avvio: se manca qualcosa, il processo si ferma e dice cosa

