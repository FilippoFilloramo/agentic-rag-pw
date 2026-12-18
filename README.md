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

## Avvio (base G0)

Ogni comando si lancia dalla cartella del progetto.

**1. Configurazione**

```bash
cp .env.example .env                                              # Git Bash, Linux, macOS
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

```powershell
Copy-Item .env.example .env                                       # PowerShell
uv run python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Apri `.env` e incolla il segreto dopo `JWT_SECRET=`.

**2. Database**

```bash
docker compose up -d
docker compose ps        # aspetta che STATUS dica (healthy)
```

**3. Dipendenze + schema + corpus**

```bash
uv sync
uv run alembic upgrade head
uv run python -m scripts.carica_corpus
```

**4. Indice base (vista fixed)**

```bash
uv run python -m scripts.costruisci_indice --viste fixed
```

**5. Test**

```bash
uv run pytest -q
```

## Giorno 1 (G1) - Il banco e il recupero

Obiettivo G1: misurare il recupero con un banco ripetibile (3 viste + retrieval lessicale/ibrido/rerank) prima di cambiare il servizio.

### Cosa è stato implementato nel codice (G1)

- `src/services/rag_config.py`: configurazione esplicita del RAG (`vista`, `recupero`, `k`, `rerank`) con `nome()` e `differenze()`.
- `src/lib/metriche.py`: metriche retrieval `hit_at_k`, `reciprocal_rank`, `ndcg_at_k`.
- `src/llm/rerank.py` + `src/llm/factory.py`: reranker locale (cross-encoder) e factory `get_reranker`.
- `src/services/retrieval_service.py`: ricerca vettoriale/lessicale/ibrida (RRF), filtro permessi nel WHERE, `recupera()`.
- `src/services/ingest_service.py` + `scripts/costruisci_indice.py`: viste `fixed`, `hierarchical`, `contextual` (con frase di contesto).
- `scripts/banco.py`: banco misure (`--selettivita`, `--rumore`, `--tutte`, `--tabella`).
- `scripts/verifica_golden.py`: verifica casi golden vs corpus/vista.
- `tests/test_banco.py`, `tests/test_viste.py` + aggiornamenti test comandi.

### Flusso comandi G1 (da eseguire in ordine)

```bash
# 1) DB + dipendenze (se non già fatti)
docker compose up -d
uv sync
uv run alembic upgrade head
uv run python -m scripts.carica_corpus

# 2) Costruisci le 3 viste (fixed/hierarchical/contextual)
uv run python -m scripts.costruisci_indice --viste fixed hierarchical contextual

# 3) Verifica golden set rispetto al corpus
uv run python -m scripts.verifica_golden

# 4) Banco (misure) + tabella
uv run python -m scripts.banco --selettivita
uv run python -m scripts.banco --rumore
uv run python -m scripts.banco --tutte
uv run python -m scripts.banco --tabella
```

Note:
- `scripts.banco` salva i risultati in `misure/*.json` (e usa cache se la combinazione domanda+config è già misurata).
- Per la vista `contextual` in replay servono le frasi registrate in `data/generati/frasi_contesto.jsonl` (se mancanti, il comando lo segnala).

### Selettività e rumore (eseguiti)

`uv run python -m scripts.banco --selettivita` (output reale):

```text
domanda          fixed  hierarchical
L-01                 5             3
L-02                 2             2
L-03                 6             5
L-04                11             5
L-05                 7             5
G-01                 6             5
G-02                 7             5
G-03                 1             1
G-04                 2             2
G-05                 7             5
C-01                 1             1
C-02                 1             1
C-03                 2             1
C-04                 1             1
Q-01                 6             5
Q-02                11             5
Q-03                 2             1
Q-04                 1             1
Q-05                 5             3
B-01                10             9
B-02                 1             1

fuori dall'intervallo (1, 19): nessuna
```

`uv run python -m scripts.banco --rumore` (output reale):

```text
configurazione                          hit@k    MRR nDCG@k      ms
fixed-vettoriale-k5                     38.1%  0.245  0.181    44.1
fixed-vettoriale-k5                     38.1%  0.245  0.181    39.5

differenza fra i due giri: {'hit_at_k': 0.0, 'mrr': 0.0, 'ndcg_at_k': 0.0}; stessi chunk: True
```

Evidenza: `misure/fixed-vettoriale-k5-rumore.json`.

### Tabella confronto configurazioni (output reale `--tabella`)

Comando:

```bash
uv run python -m scripts.banco --tabella
```

Output reale:

```text
configurazione                          hit@k    MRR nDCG@k      ms
fixed-ibrido-k5                         42.9%  0.335  0.260   164.0
fixed-lessicale-k5                      61.9%  0.476  0.313    67.6
fixed-vettoriale-k5                     38.1%  0.245  0.181    59.5
hierarchical-ibrido-k5                  47.6%  0.333  0.259   218.7
hierarchical-lessicale-k5               47.6%  0.274  0.188    69.9
hierarchical-vettoriale-k5              33.3%  0.204  0.149    56.1
```

Evidenze: `misure/fixed-vettoriale-k5.json`, `misure/fixed-lessicale-k5.json`, `misure/fixed-ibrido-k5.json`, `misure/hierarchical-vettoriale-k5.json`, `misure/hierarchical-lessicale-k5.json`, `misure/hierarchical-ibrido-k5.json`.

Nota: `contextual` non eseguita in questo G1 (scelta esplicita: salto della vista contextual). Le viste fixed/hierarchical sono state costruite e misurate; la riga contextual può essere aggiunta in un run successivo se necessario.

### Estensione (1 campo solo, prima/dopo) - misurata

Estensione scelta (minima, 1 campo): **`k`** (`top_k`) nella configurazione retrieval.

- Prima: `fixed-vettoriale-k5` (baseline/partenza)
- Dopo: `fixed-vettoriale-k8` (stesso resto della config, cambia solo `k`)

Risultato prima/dopo (reale):
- Hit@k: `38.1%` -> `47.6%` (+9.5 pp)
- MRR: `0.245` -> `0.258` (+0.013)
- nDCG@k: `0.181` -> `0.196` (+0.015)
- Latenza media: `80.5 ms` -> `85.6 ms` (+5.1 ms)

Evidenza: `misure/fixed-vettoriale-k5.json`, `misure/fixed-vettoriale-k8.json`.

### Raccomandazione (3 esiti)

Scelta: **estendere** (con candidato forte da promuovere dopo conferma su contextual).

Motivazione (numeri reali, da `misure/`):
- Baseline `fixed-vettoriale-k5`: Hit@k **38.1%**, MRR **0.245**, nDCG **0.181** (`misure/fixed-vettoriale-k5.json`).
- Miglior risultato misurato: `fixed-lessicale-k5`: Hit@k **61.9%** (+23.8 pp), MRR **0.476** (+0.231), nDCG **0.313** (+0.132), latenza **67.6 ms** (`misure/fixed-lessicale-k5.json`).
- `fixed-ibrido-k5` migliora la baseline ma meno del lessicale (Hit@k 42.9%, MRR 0.335, nDCG 0.260, latenza 164.0 ms).
- Le varianti `hierarchical` misurate non battono `fixed-lessicale-k5` (best hierarchical: `hierarchical-ibrido-k5` Hit@k 47.6%, MRR 0.333, nDCG 0.259 ma latenza 218.7 ms).
- Rumore stabile: due run identici `fixed-vettoriale-k5` con differenza 0.0 su tutte le metriche e stessi chunk (`misure/fixed-vettoriale-k5-rumore.json`).
- Estensione `k` (1 campo) su baseline: migliora (Hit@k 38.1%→47.6%, MRR 0.245→0.258, nDCG 0.181→0.196) ma resta molto sotto `fixed-lessicale-k5`.

Nota: la vista/config `contextual` è stata saltata in questo G1 per scelta operativa. La raccomandazione è quindi basata su fixed/hierarchical; se in futuro si vuole completare il confronto, aggiungere contextual e rieseguire `--tutte/--tabella` (candidato attuale: `fixed-lessicale-k5`).

### Decisione `POST /domanda` (non cambiare a occhi)

- Decisione attuale: **mantenere temporaneamente `fixed-vettoriale-k5` (partenza)** nel codice, **ma con candidato di promozione `fixed-lessicale-k5`** supportato dai numeri.
- Perché: `fixed-lessicale-k5` è nettamente migliore della partenza su tutte le metriche misurate (Hit@k 61.9% vs 38.1%, MRR 0.476 vs 0.245, nDCG 0.313 vs 0.181; `misure/fixed-lessicale-k5.json` vs `misure/fixed-vettoriale-k5.json`).
- Nota: la vista `contextual` è stata saltata per scelta operativa in questo G1; la decisione resta prudente lato codice, ma i numeri misurati indicano già `fixed-lessicale-k5` come candidato forte.
- Azione di promozione (quando confermata): cambiare solo 1 campo in config (`recupero` da `vettoriale` a `lessicale`) mantenendo vista `fixed` e `k=5`.

### AI Code Review (minimo 4 voci, almeno 1 non corretta)

1. **Permessi nel retrieval (corretta)**: filtro visibilità applicato nella query (`search_lexical_for_user`/`search_for_user`, clausola `visibility` in SQL), non post-filtro.
2. **Fallback ibrido (corretta)**: in `recupera()` se il ramo lessicale non trova candidati (`NessunChunkError`) il recupero degrada al vettoriale invece di fallire.
3. **Config/contratto (corretta)**: `RAGConfig` è `frozen` + `extra=forbid`, valida tipi/valori; il banco confronta varianti a campo singolo rispetto alla partenza.
4. **Copertura contextual (NON eseguita per scelta esplicita, limite dichiarato)**: la vista `contextual` non è stata costruita/misurata in questo G1 su richiesta; il confronto è quindi limitato a fixed/hierarchical (con evidenze complete su queste viste).

### Nota demo (2 minuti)

Da mostrare nella demo:
1. `POST /domanda` con token operator/compliance (ruoli diversi) e risposta con fonti + configurazione.
2. Output di `uv run python -m scripts.banco --tabella` (o screenshot) e la scelta promuovere/estendere/tenere basata sui numeri.
3. Punto sicurezza: il filtro permessi è nella query di recupero.

## Interrogare il servizio

Avvia il servizio, e lascia aperto quel terminale:

```bash
uv run uvicorn src.main:app --port 8000
```

Token di prova:

```bash
uv run python -m scripts.emetti_token
```

Esempio (PowerShell):

```powershell
$token = uv run python -m scripts.emetti_token --utente mbianchi
$corpo = @{ domanda = "Quanti soci deve avere almeno una banca di credito cooperativo?" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/domanda `
  -Headers @{ Authorization = "Bearer $token"; "Content-Type" = "application/json; charset=utf-8" } `
  -Body ([System.Text.Encoding]::UTF8.GetBytes($corpo))
```

## Comandi utili (G0/G1)

```bash
uv run python -m scripts.costruisci_indice --viste fixed
uv run python -m scripts.costruisci_indice --viste fixed hierarchical contextual
uv run python -m scripts.costruisci_indice --viste contextual --stima
uv run python -m scripts.verifica_golden
uv run python -m scripts.banco --selettivita
uv run python -m scripts.banco --rumore
uv run python -m scripts.banco --tutte
uv run python -m scripts.banco --tabella
```

## Flusso con la chiave (opzionale)

Se vuoi usare OpenAI/compatibile (con costi), imposta nel `.env`:
- `OPENAI_API_KEY=...`
- `LLM_PROVIDER=openai`
- `EMBEDDER=openai`

Poi usa i comandi di stima prima di lanciare chiamate reali:

```bash
uv run python -m scripts.costruisci_indice --viste fixed --stima
uv run python -m scripts.costruisci_indice --viste fixed
uv run python -m scripts.genera_risposte --stima
uv run python -m scripts.genera_risposte
```

Con `MAX_CHIAMATE` il comando si ferma prima della prima chiamata se il piano supera il tetto.

## Test e controlli

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy .
```

Controlli utili G1 (statici/locali):
```bash
uv run pytest -q
uv run mypy --strict src/services/rag_config.py src/lib/metriche.py src/llm/rerank.py src/llm/factory.py src/services/retrieval_service.py src/services/rag_service.py src/api/domanda.py src/llm/replay.py src/observability/cost_tracker.py src/services/ingest_service.py scripts/costruisci_indice.py scripts/verifica_golden.py scripts/banco.py tests/test_banco.py tests/test_viste.py
```

## Dove sono le cose

| Percorso | Che cosa |
|---|---|
| `src/config.py` | configurazione: modelli, prezzi, tetti, chunking |
| `src/db/` | tabelle `documents` e `document_chunks`, sessione async |
| `src/services/rag_config.py` | configurazione RAG (interruttori) usata da retrieval/banco |
| `src/services/` | ingest viste, retrieval con permessi, servizio RAG |
| `src/lib/metriche.py` | metriche Hit@k / MRR / nDCG@k |
| `scripts/banco.py` | banco selettività/rumore/confronto configurazioni |
| `scripts/costruisci_indice.py` | costruzione viste fixed/hierarchical/contextual |
| `scripts/verifica_golden.py` | verifica golden vs corpus/indice |
| `tests/test_banco.py` | test metriche/fusione/config |
| `tests/test_viste.py` | test viste/permessi/rerank/contesto |
| `data/generati/` | artefatti generati (risposte, frasi contesto, ecc.) |
| `misure/` | output JSON del banco (evidenza numeri README) |

## Se qualcosa non va

- **La porta 55433 è occupata.** Cambia `"55433:5432"` nel `docker-compose.yml` e la porta in `DATABASE_URL` e `TEST_DATABASE_URL` nel `.env`.
- **"Configurazione non valida: il progetto non parte".** Il messaggio dice quale variabile manca.
- **Hai cambiato embedder.** L'indice va ricostruito nel DB giusto (`rag` per locale, `rag_openai` per OpenAI).
- **Accenti storti in Git Bash.** `export PYTHONUTF8=1` prima dei comandi.
- **Avviso symlink huggingface su Windows.** Innocuo; opzionale `HF_HUB_DISABLE_SYMLINKS_WARNING=1`.
- **Modello embedding riscaricato.** Imposta `FASTEMBED_CACHE_PATH` nel `.env`.

## Nota su segreti e Git

- `.env` è ignorato da git (non committarlo).
- Prima di ogni commit: `git grep -nE "sk-[A-Za-z0-9_-]{20,}"`
- I file di teoria restano fuori da questa repo progetto.

## Giorno 2 (G2) — Il referto sulle tecniche

### Implementazione G2

- Golden set multi-turno (`T-01..T-04`) con storia e controllo in `verifica_golden`.
- `RAGConfig` esteso con `trasformazione`, `riassunti`, `trasformazione_condizionale` (estensione).
- Trasformazioni della domanda: riscrittura, multi-query, HyDE, step-back (`src/services/trasformazioni.py`).
- RAPTOR: albero dei riassunti con visibilità ereditata e vista collassata (`src/services/raptor.py`).
- Autocorrezione CRAG/Self-RAG con tetto tentativi (`src/services/autocorrezione.py`).
- Contatore e registratore LLM (`src/llm/contatore.py`, `src/llm/registro.py`).
- Agente RAG con strumento `cerca` e ruolo preso dal token (`src/agents/rag_agente.py`).
- Endpoint `POST /domanda` con modalità `partenza`, `migliore`, `agente`.
- Comandi: `scripts/trasforma.py`, `scripts/autocorrezione.py`, `scripts/agente.py`, `scripts/referto.py`, `scripts/estensione.py`; estesi `scripts/banco.py` e `scripts/costruisci_indice.py`.
- Test G2: 115 test passati con `uv run pytest -q`; `mypy --strict src scripts` e `ruff check src scripts tests` puliti.

### Referto (G2)

Flusso eseguito sul progetto, con i file registrati in `data/generati/`:

```bash
docker compose up -d
uv run python -m scripts.verifica_golden
uv run python -m scripts.trasforma
uv run python -m scripts.costruisci_indice --viste contextual
uv run python -m scripts.costruisci_indice --viste raptor
uv run python -m scripts.banco --selettivita
uv run python -m scripts.banco --g2
uv run python -m scripts.banco --multiturno
uv run python -m scripts.banco --insieme
uv run python -m scripts.banco --vista contextual --recupero vettoriale
uv run python -m scripts.banco --vista contextual --recupero lessicale
uv run python -m scripts.banco --vista contextual --recupero ibrido
uv run python -m scripts.autocorrezione
uv run python -m scripts.agente
uv run python -m scripts.estensione
uv run python -m scripts.referto
uv run pytest -q
```

Output del referto (`misure/referto.json`):

| Configurazione | hit@5 | MRR | nDCG@5 | latenza mediana (ms) | chiamate al modello | costo per richiesta (USD) |
|---|--:|--:|--:|--:|--:|--:|
| `hierarchical-vettoriale-k5` | 33,3% | 0,204 | 0,149 | 56,1 | 1,00 | 0,000154 |
| `hierarchical-vettoriale-raptor-k5` | 33,3% | 0,198 | 0,143 | 25,9 | 1,00 | 0,000154 |
| `fixed-vettoriale-k5` | 38,1% | 0,245 | 0,181 | 80,5 | 1,00 | 0,000179 |
| `fixed-ibrido-k5` | 42,9% | 0,335 | 0,260 | 164,0 | 1,00 | 0,000180 |
| `fixed-lessicale-k5` | 61,9% | 0,476 | 0,313 | 67,6 | 1,00 | 0,000182 |
| `hierarchical-ibrido-raptor-k5` | 47,6% | 0,325 | 0,252 | 61,2 | 1,00 | 0,000187 |
| `hierarchical-ibrido-k5` | 47,6% | 0,333 | 0,259 | 218,7 | 1,00 | 0,000190 |
| `contextual-vettoriale-k5` | 47,6% | 0,476 | 0,338 | 27,6 | 1,00 | 0,000197 |
| `contextual-ibrido-k5` | 57,1% | 0,442 | 0,328 | 97,0 | 1,00 | 0,000202 |
| `fixed-ibrido-hyde-condizionale-k5` | 42,9% | 0,307 | 0,207 | 92,0 | 1,43 | 0,000207 |
| `fixed-vettoriale-stepback-k5` | 23,8% | 0,139 | 0,087 | 49,7 | 2,00 | 0,000209 |
| `fixed-ibrido-stepback-k5` | 42,9% | 0,278 | 0,204 | 76,6 | 2,00 | 0,000210 |
| `hierarchical-ibrido-stepback-k5` | 57,1% | 0,356 | 0,253 | 84,4 | 2,00 | 0,000216 |
| `fixed-vettoriale-riscrittura-k5` | 52,4% | 0,319 | 0,230 | 42,3 | 2,00 | 0,000219 |
| `fixed-ibrido-riscrittura-k5` | 66,7% | 0,454 | 0,320 | 46,7 | 2,00 | 0,000221 |
| `hierarchical-lessicale-raptor-k5` | 47,6% | 0,270 | 0,185 | 17,7 | 1,00 | 0,000221 |
| `hierarchical-lessicale-k5` | 47,6% | 0,274 | 0,188 | 69,9 | 1,00 | 0,000224 |
| `contextual-lessicale-k5` | 61,9% | 0,512 | 0,341 | 33,8 | 1,00 | 0,000229 |
| `contextual-ibrido-stepback-k5` | 61,9% | 0,424 | 0,325 | 77,0 | 2,00 | 0,000231 |
| `hierarchical-ibrido-multiquery-k5` | 52,4% | 0,373 | 0,268 | 180,7 | 2,00 | 0,000231 |
| `fixed-ibrido-multiquery-k5` | 61,9% | 0,450 | 0,319 | 155,1 | 2,00 | 0,000239 |
| `hierarchical-ibrido-riscrittura-k5` | 57,1% | 0,401 | 0,285 | 51,5 | 2,00 | 0,000239 |
| `contextual-ibrido-riscrittura-k5` | 71,4% | 0,517 | 0,370 | 55,1 | 2,00 | 0,000240 |
| `fixed-vettoriale-multiquery-k5` | 42,9% | 0,274 | 0,216 | 139,5 | 2,00 | 0,000240 |
| `fixed-vettoriale-hyde-k5` | 57,1% | 0,516 | 0,264 | 39,8 | 2,00 | 0,000243 |
| `fixed-ibrido-hyde-k5` | 76,2% | 0,483 | 0,291 | 125,9 | 2,00 | 0,000247 |
| `hierarchical-ibrido-hyde-k5` | 71,4% | 0,603 | 0,370 | 77,0 | 2,00 | 0,000258 |
| `contextual-ibrido-multiquery-k5` | 57,1% | 0,444 | 0,315 | 165,3 | 2,00 | 0,000259 |
| `contextual-ibrido-hyde-k5` | 85,7% | 0,589 | 0,406 | 81,2 | 2,00 | 0,000268 |
| `agente` | 95,2% | 0,803 | 0,562 | — | 2,23 | 0,000531 |
| `contextual-lessicale-k5, con la frase, controlli spenti` | risposte giuste 11/21 | astensioni corrette 4/4 | con la frase 4/4 | — | 1,00 | 0,000220 |
| `contextual-lessicale-k5, con la frase, controlli accesi` | risposte giuste 9/21 | astensioni corrette 4/4 | con la frase 3/4 | — | 2,72 | 0,000419 |
| `contextual-lessicale-k5, senza la frase, controlli spenti` | risposte giuste 11/21 | astensioni corrette 4/4 | con la frase 0/4 | — | 1,00 | 0,000254 |
| `contextual-lessicale-k5, senza la frase, controlli accesi` | risposte giuste 9/21 | astensioni corrette 4/4 | con la frase 3/4 | — | 2,60 | 0,000402 |

Tre configurazioni G2 scelte, ognuna confrontata con `contextual-ibrido-k5` cambiando un campo solo:

1. `contextual-ibrido-riscrittura-k5` vs `contextual-ibrido-k5`: hit@5 71,4% vs 57,1% (+14,3 pp), MRR 0,517 vs 0,442, nDCG@5 0,370 vs 0,328, chiamate 2,00 vs 1,00, costo 0,000240 vs 0,000202 USD.
2. `contextual-ibrido-hyde-k5` vs `contextual-ibrido-k5`: hit@5 85,7% vs 57,1% (+28,6 pp), MRR 0,589 vs 0,442, nDCG@5 0,406 vs 0,328, chiamate 2,00 vs 1,00, costo 0,000268 vs 0,000202 USD.
3. `contextual-ibrido-multiquery-k5` vs `contextual-ibrido-k5`: hit@5 57,1% vs 57,1% (0,0 pp), MRR 0,444 vs 0,442, nDCG@5 0,315 vs 0,328 (-0,013), chiamate 2,00 vs 1,00, costo 0,000259 vs 0,000202 USD.

Altre evidenze G2 nei `misure/`:

- **Multi-turno** (`misure/multiturno.json`): senza storia la domanda non basta (hit@5 0,0% per tutte le basi); con la riscrittura si passa a `fixed-vettoriale-k5` 25,0%, `fixed-ibrido-k5` 75,0%, `hierarchical-ibrido-k5` 100,0%, `contextual-ibrido-k5` 100,0%, `contextual-lessicale-k5` 75,0%.
- **RAPTOR sulle domande d'insieme** (`misure/raptor-insieme.json`): riassunti nei primi 5 chunk, spento → acceso: `hierarchical-vettoriale-k5` 0/5 → 3/5, `hierarchical-lessicale-k5` 0/5 → 0/5, `hierarchical-ibrido-k5` 0/5 → 2/5.
- **Autocorrezione** (`misure/autocorrezione.json`, 21 domande con risposta + 4 di astensione): CRAG scarta 92 chunk su 125 al primo tentativo, 7 domande senza chunk pertinenti, 3 ritentativi; rumore del giudice 120 giudizi uguali su 125. Colonne: con la frase, controlli spenti 11/21 giuste e 4/4 astensioni corrette (4/4 con la frase); controlli accesi 9/21 e 4/4 (3/4 con la frase). Senza la frase, controlli spenti 11/21 e 4/4 (0/4 con la frase); controlli accesi 9/21 e 4/4 (3/4 con la frase).
- **Agente** (`misure/agente.json`): hit@5 95,2%, MRR 0,803, nDCG@5 0,562 contro `contextual-lessicale-k5` 61,9%/0,512/0,341 e `contextual-ibrido-hyde-k5` 85,7%/0,589/0,406; passi medi 2,23, ricerche medie 1,23, costo 0,000531 USD/richiesta, uscite `model` 30/30, astensioni corrette 4/4 (2 con la frase), riassunti nel contesto nelle domande d'insieme 1/5, viste usate: contextual 28, hierarchical 3, raptor 6, fixed 0.

### Estensione G2 — trasformazione condizionale

- Scelta: campo `trasformazione_condizionale` in `RAGConfig`; la regola salta la trasformazione quando la domanda cita già un articolo o contiene almeno due termini tecnici del lessico normativo, e la applica sempre quando c'è una storia.
- Misura prima/dopo (`misure/estensione-condizionale.json`, 21 domande con chunk):
  - domande saltate dalla regola: **12/21**;
  - `fixed-ibrido-hyde-k5`: hit@5 **76,2%**, MRR **0,483**, nDCG@5 **0,291**, latenza mediana 125,9 ms, chiamate totali **2,00**, costo **0,000247 USD/richiesta**;
  - `fixed-ibrido-hyde-condizionale-k5`: hit@5 **42,9%**, MRR **0,307**, nDCG@5 **0,207**, latenza mediana 92,0 ms, chiamate totali **1,43**, costo **0,000207 USD/richiesta**;
  - delta hit@5 **-33,3 pp**, MRR **-0,176**, nDCG@5 **-0,084**.
- Approvate/scartate: **scartare** la regola condizionale come default (risparmia 0,57 chiamate e 0,000040 USD per richiesta, ma perde troppa qualità); resta implementata e testata, non promossa. La prova è `tests/test_estensione.py` (`test_se_la_regola_dice_no_il_modello_della_trasformazione_non_si_chiama`); il comando è `uv run python -m scripts.estensione`.

### Raccomandazione G2 (tre esiti)

- **Adottare**: `contextual-ibrido-hyde-k5` è la configurazione G2 migliore per il recupero (hit@5 85,7%, MRR 0,589, nDCG@5 0,406, 2 chiamate, costo 0,000268 USD/richiesta, latenza mediana 81,2 ms); rispetto a `contextual-ibrido-k5` guadagna +28,6 pp di hit@5 spendendo 0,000066 USD in più a richiesta. HyDE però dipende dalla conoscenza del modello: su documenti che il modello non ha mai letto il guadagno va rimisurato.
- **Scartare**: `fixed-ibrido-hyde-condizionale-k5` (-33,3 pp di hit@5 rispetto a `fixed-ibrido-hyde-k5`) e `contextual-ibrido-multiquery-k5` (nessun guadagno di hit@5 su `contextual-ibrido-k5`, nDCG@5 -0,013, costo maggiore).
- **Dichiarare non misurabile**: l'effetto di HyDE su documenti mai visti dal modello e la separazione dei permessi sul corpus del corso (tutto pubblico); i permessi sono provati sui dati di prova riservati.

### Decisione `POST /domanda` (G2)

- In codice resta `MIGLIORE = contextual-lessicale-k5`: hit@5 61,9%, MRR 0,512, nDCG@5 0,341, 1 chiamata, costo 0,000229 USD/richiesta, latenza mediana 33,8 ms; è l'unica configurazione con risposte registrate per la modalità `migliore`.
- `contextual-ibrido-hyde-k5` recupera di più (hit@5 85,7% vs 61,9%, +23,8 pp) ma costa una chiamata e 0,000039 USD in più a richiesta, e il guadagno va rimisurato su documenti nuovi; senza chiave API non si mette in servizio.
- Scelta: mantenere `contextual-lessicale-k5` in produzione offline; passare a `contextual-ibrido-hyde-k5` solo con un modello vero, una nuova generazione di risposte registrate e una nuova misura.

### AI Code Review (G2)

1. **Identità (corretta)**: il ruolo arriva solo dal token verificato; `ArgomentiCerca` usa `extra="forbid"` e non espone `ruolo`; test dedicato `test_l_agente_cerca_con_il_ruolo_del_token`.
2. **Limiti (corretta)**: `agente_max_passi` e `agente_budget_usd` stanno in configurazione; i comandi G2 hanno `--stima` e rispettano `MAX_CHIAMATE`.
3. **Testo generato (corretta)**: i riassunti RAPTOR ereditano la visibilità più restrittiva dei membri; `fonte_del_chunk` esclude i riassunti dal giudizio di pertinenza; la provenienza è registrata negli artefatti.
4. **Scala e guasti (non corretta, con motivo)**: il provider va in timeout/errore e il RAG degrada con i chunk, ma non c'è un retry automatico sul generatore; scelto di non aggiungerlo in questa iterazione per non duplicare costo e latenza senza una misura dedicata.
