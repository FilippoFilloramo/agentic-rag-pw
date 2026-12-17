# lipari-rag-compliance

L'assistente normativo dell'ufficio Compliance di LipariBank. Risponde a domande sul Testo Unico
Bancario, sul decreto antiriciclaggio e sul decreto sui servizi di pagamento, e ogni risposta
porta le sue fonti: l'articolo, il chunk, la configurazione con cui è stata prodotta.

Questo è il **RAG di partenza**, quello da migliorare: chunking a lunghezza fissa, sola ricerca
vettoriale, i primi cinque chunk al modello. Il filtro dei permessi sta nella query di
recupero, il ruolo di chi chiede viene dal token, e il servizio ha un endpoint solo,
`POST /domanda`. Tutto gira **senza chiave e senza costi**: l'embedding si calcola sul tuo
processore, e le risposte del modello sono registrate nel progetto, con la loro provenienza.

## Che cosa serve

- **Docker** (su Windows, Docker Desktop avviato) per Postgres con pgvector.
- **[uv](https://docs.astral.sh/uv/)**. Python 3.12 lo installa uv, se manca.
- Circa 1,5 GB liberi: l'ambiente Python, il modello di embedding (240 MB), il database.
- La porta **55433** libera (se non lo è, vedi in fondo).

Nessuna chiave API. Se ne hai una OpenAI, c'è un secondo flusso, in fondo.

## Avvio

Ogni comando si lancia dalla cartella del progetto. I tempi sono quelli misurati su Windows 11
con PowerShell 5.1, senza GPU, partendo da una copia appena scaricata e con la cache di uv
vuota. Il passo lungo è l'embedding, che usa tutti i core del processore: sulla stessa
macchina, con un core solo, la vista ha chiesto 6 minuti e mezzo invece di un minuto e mezzo.
Il primo download dell'immagine di Postgres dipende dalla tua rete, e non è nella tabella.

| # | Passo | Tempo misurato |
|:-:|---|:-:|
| 1 | la configurazione, `.env` | a mano |
| 2 | il database, `docker compose up -d` | 4 s, con l'immagine già scaricata |
| 3 | le dipendenze, `uv sync` | 18 s |
| 4 | lo schema, `alembic upgrade head` | 12 s |
| 5 | il corpus, `scripts.carica_corpus` | 3 s |
| 6 | l'indice, `scripts.costruisci_indice --viste fixed` | 1 min 48 s, compreso il download del modello |
| 7 | i test, `pytest` | 37 s |

**1. La configurazione.** Copia l'esempio e genera il segreto che firma i token.

```bash
cp .env.example .env                                              # Git Bash, Linux, macOS
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```powershell
Copy-Item .env.example .env                                       # PowerShell
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Apri `.env` con l'editor e incolla il segreto dopo `JWT_SECRET=`. Con l'editor, non con
`echo ... >> .env`: in PowerShell 5.1 quel comando scrive il file in UTF-16, e la riga non si
legge più. Gli altri valori di `.env.example` vanno bene così.

**2. Il database.** Il Compose avvia Postgres 16 con pgvector sulla porta 55433, e al primo
avvio crea tre database: `rag` (il tuo), `rag_openai` (per il flusso con la chiave) e
`rag_test` (per i test).

```bash
docker compose up -d
docker compose ps        # aspetta che STATUS dica (healthy)
```

**3-6. Le dipendenze, lo schema, il corpus, l'indice.**

```bash
uv sync
uv run alembic upgrade head
uv run python -m scripts.carica_corpus
uv run python -m scripts.costruisci_indice --viste fixed
```

`carica_corpus` porta nella tabella `documents` i 516 articoli di `data/corpus.json` (2.392
commi, 184.969 parole). `costruisci_indice` li taglia in chunk da `CHUNK_SIZE` caratteri con
`CHUNK_OVERLAP` di sovrapposizione (1.000 e 200: sono dichiarati una volta sola, nel `.env`),
salta i 19 articoli abrogati e i 2 senza testo, e ne calcola gli embedding: con i valori del
`.env.example` sono **1.881 chunk**. La prima volta scarica il modello di embedding, 240 MB.

**7. I test.**

```bash
uv run pytest -q
```

I test usano il database `rag_test` e lo **svuotano a ogni esecuzione**: mai quello su cui lavori.
Non chiamano nessun modello a pagamento. Uno solo usa il modello di embedding vero, per
controllare la dimensione dei vettori.

## Interrogare il servizio

Avvia il servizio, e lascia aperto quel terminale:

```bash
uv run uvicorn src.main:app --port 8000
```

Il servizio non ha un login: verifica i token, e i token di prova li emette uno script, per due
utenti con ruoli diversi.

```bash
uv run python -m scripts.emetti_token
# mbianchi (operator, vede: public, internal)
# grossi (compliance_lead, vede: public, internal, compliance_only)
```

Da un secondo terminale, una domanda con il token di `mbianchi`. In Git Bash, Linux o macOS:

```bash
TOKEN=$(uv run python -m scripts.emetti_token --utente mbianchi)
curl -s -X POST localhost:8000/domanda \
  -H "Authorization: Bearer $TOKEN" -H "Content-Type: application/json" \
  -d '{"domanda": "Quanti soci deve avere almeno una banca di credito cooperativo?"}'
```

In PowerShell (il `curl` di PowerShell 5.1 è un altro comando, e il corpo va mandato in UTF-8):

```powershell
$token = uv run python -m scripts.emetti_token --utente mbianchi
$corpo = @{ domanda = "Quanti soci deve avere almeno una banca di credito cooperativo?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/domanda `
  -Headers @{ Authorization = "Bearer $token" } -ContentType "application/json; charset=utf-8" `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($corpo)) | ConvertTo-Json -Depth 5
```

La risposta ha cinque parti:

- `risposta`, con i riferimenti `[fonte-N]` ai chunk;
- `fonti`, i chunk citati davvero: id, articolo da cui comincia il chunk, estratto,
  similarità;
- `astenuta`, vero quando il sistema dice di non sapere;
- `configurazione`, con che cosa è stata prodotta: ruolo, vista, ricerca, top-k, soglia,
  embedder e modello. Chi la legge deve poterla rifare;
- `registrazione`, presente quando la risposta viene da un artefatto registrato (sotto).

Il ruolo viene **solo dal token**. Un campo `ruolo` nel corpo della richiesta non è un'opzione
ignorata, è un errore 422; una richiesta senza token è un 401.

## Le risposte registrate

Senza chiave, il modello che genera è un dato: `LLM_PROVIDER=replay` legge le risposte da
`data/generati/risposte_base.jsonl`, una per ogni domanda di `evals/golden.jsonl`. Ogni riga ha:

- una **chiave stabile**, `risposta_base:<id della domanda>`. La risposta si cerca per chiave,
  non per testo del prompt: il prompt contiene i chunk recuperati, e basterebbe un chunking
  diverso per far mancare la risposta senza dire perché;
- la **provenienza**: il modello che l'ha scritta, la data, il nome del prompt di sistema, e i
  messaggi interi che il modello ha ricevuto.

Due conseguenze. Una domanda che non è nel golden set, in replay, ha due esiti possibili: se
nessun chunk supera `SOGLIA_SIMILARITA` il sistema si astiene senza chiamare il modello;
altrimenti risponde con un errore 503 `RISPOSTA_NON_REGISTRATA`. Non inventa una risposta, e
non ne restituisce una di un'altra domanda. E se cambi il prompt, il chunking o i chunk recuperati, la risposta
registrata torna lo stesso, ma con `registrazione.contesto_cambiato: true`: è stata scritta
leggendo un contesto diverso dal tuo, e le sue citazioni potrebbero non corrispondere più.

## Con una chiave OpenAI

Lo stesso codice, con un altro flusso acceso dalla configurazione. Cambiano l'embedder (vettori
da 1.536 invece che da 384), il modello che genera (dal vivo invece che registrato) e il
database: i vettori di due modelli non stanno nella stessa colonna, quindi il flusso con la
chiave usa `rag_openai`, e le due tabelle restano una accanto all'altra.

**Nel `.env`** cambiano queste righe:

```
LLM_PROVIDER=openai
OPENAI_API_KEY=<la tua chiave>
EMBEDDER=openai
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIM=1536
DATABASE_URL=postgresql+asyncpg://rag:rag@localhost:55433/rag_openai
```

Il nome del modello che genera (`LLM_MODEL`) e i suoi prezzi (`PREZZO_*`) stanno nel `.env` e
non nel codice: quando un modello viene spento, si cambiano quelle righe. Prima di cominciare,
controlla che il modello configurato esista ancora:

```bash
uv run python -m scripts.controlla_modello
```

Poi lo schema nel secondo database, il corpus, e **il conto prima di spendere**: ogni comando che
chiama un modello accetta `--stima`, che stampa quante chiamate farebbe e quanto costerebbero
con i prezzi della configurazione, senza farne nessuna.

```bash
uv run alembic upgrade head
uv run python -m scripts.carica_corpus
uv run python -m scripts.costruisci_indice --viste fixed --stima
uv run python -m scripts.costruisci_indice --viste fixed
uv run python -m scripts.genera_risposte --stima
uv run python -m scripts.genera_risposte
```

Con i prezzi del `.env.example`, `--stima` dice: l'indice, 8 chiamate e circa 0,008 USD;
le risposte alle 30 domande, 31 chiamate e circa 0,012 USD. È un conto per eccesso: assume il
contesto pieno e risposte lunghe quanto il massimo.

Ogni comando rispetta `MAX_CHIAMATE` (200 nel `.env.example`): se il piano lo supererebbe, si
ferma **prima** della prima chiamata, non a metà. Il budget del fornitore non ferma la spesa in
tempo; questo sì.

`genera_risposte` riscrive `data/generati/risposte_base.jsonl` con il tuo modello e la data di
oggi. Da lì le tue risposte sono quelle che il servizio restituisce anche tornando a
`LLM_PROVIDER=replay`, e i tuoi numeri sono tuoi: una misura vale per la configurazione in cui è
stata presa.

**La chiave non entra nel repository.** Sta nel `.env`, che è nel `.gitignore`. Prima di ogni
commit, questo controllo non deve trovare niente:

```bash
git grep -nE "sk-[A-Za-z0-9_-]{20,}"
```

**Senza chiave, con un modello gratuito.** `OPENAI_BASE_URL` fa parlare il provider con un
server compatibile con l'API di OpenAI (per esempio uno locale) al posto di OpenAI: con
`LLM_PROVIDER=openai`, `OPENAI_BASE_URL=http://localhost:11434/v1` e `LLM_MODEL` con il nome del
modello che quel server espone. I numeri, allora, cambiano da modello a modello.

## Test e controlli

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy .
```

## Dove sono le cose

| Percorso | Che cosa |
|---|---|
| `src/config.py` | la configurazione: modelli, prezzi, tetti, chunking. Il solo posto dove stanno |
| `src/db/` | le due tabelle, `documents` e `document_chunks`, e la sessione asincrona |
| `alembic/versions/` | la migrazione, una sola: lo schema intero, con la dimensione del vettore dal `.env` |
| `src/lib/` | il chunking, la lettura del corpus e del golden set |
| `src/services/` | la costruzione delle viste, il recupero con i permessi, il RAG con le citazioni |
| `src/auth/` | quali livelli vede ogni ruolo, e la verifica del token |
| `src/llm/` | l'interfaccia del modello e i provider (`replay`, OpenAI), gli embedder, i prompt |
| `src/agents/` | il ciclo dell'agente, con il tetto ai passi e il budget; nessuno strumento ancora |
| `src/observability/` | il listino, il contatore delle chiamate, la stima |
| `scripts/` | caricare il corpus, costruire l'indice, emettere i token, rigenerare le risposte |
| `data/` | il corpus e, in `generati/`, le risposte registrate |
| `evals/golden.jsonl` | le 30 domande di prova, con la stringa attesa e la categoria |

**La tabella `document_chunks` ha già tutte le colonne che servono**: `vista` (oggi c'è solo
`fixed`), `livello` e `percorso` per le viste che costruirai, `testo_ricerca` (un `tsvector`
in italiano con il suo indice GIN) per la ricerca per parole. Non c'è nessuna migrazione da
scrivere.

## Se qualcosa non va

- **La porta 55433 è occupata.** Cambia `"55433:5432"` nel `docker-compose.yml` e la porta in
  `DATABASE_URL` e `TEST_DATABASE_URL` nel `.env`.
- **«Configurazione non valida: il progetto non parte.»** Il messaggio dice quale variabile e
  che cosa ci va.
- **Hai cambiato embedder.** L'indice va ricostruito, e nel database giusto: `rag` per
  l'embedder locale, `rag_openai` per quello di OpenAI. Se sbagli, `costruisci_indice` si ferma
  prima di calcolare un solo vettore e dice perché.
- **Gli accenti escono storti in Git Bash.** `export PYTHONUTF8=1` prima dei comandi.
- **Un avviso di `huggingface_hub` sui symlink, su Windows.** È innocuo: il modello si scarica lo
  stesso. Si spegne con `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.
- **Il modello di embedding si riscarica.** fastembed lo tiene nella cartella temporanea del
  sistema; per tenerlo altrove, `FASTEMBED_CACHE_PATH` nel `.env`.
