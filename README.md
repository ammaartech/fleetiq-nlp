# FleetIQ: NLP Fleet Intelligence System

Built for **TransLogix Fleet Services** (10,000 vehicles across Bengaluru, Chennai, Hyderabad, Mumbai, Pune and
Delhi). FleetIQ reads unstructured fleet text (driver complaints, technician reports, maintenance records, vehicle
alerts, accident reports, customer complaints, service-centre notes and technical manuals) and turns it into
structured, searchable information: a standard fault name, severity, extracted vehicle details, similar past
incidents and answers to questions.

| Layer | Technology | Folder |
|---|---|---|
| Frontend | React + Vite (JavaScript, UI only) | `src/` |
| API | Python serverless functions on Vercel | `api/` |
| NLP engine | Python + NumPy (BERT runs in NumPy, so no PyTorch is needed) | `fleetiq/` |
| Tests | Python `unittest` (40 tests) | `tests/` |

## Quick start (local)
Requires Node 18+ and Python 3.9+ with NumPy (`pip install -r requirements.txt`).
```bash
npm install
npm run api      # terminal 1: Python API on http://127.0.0.1:8000
npm run dev      # terminal 2: UI on http://localhost:5173 (calls to /api go to the Python API)
npm test         # run the test suite
```

## Deploy to Vercel
1. Push this repository to GitHub.
2. In Vercel choose **Add New → Project**, import the repo and click **Deploy**. Vite and the Python functions
   in `api/` are detected automatically; `requirements.txt` installs NumPy.
3. No environment variables are required. Optional: `ALLOWED_ORIGINS` (comma-separated) if another website
   must call the API from a browser.

The BERT model weights (`fleetiq/models/minilm/weights.npz`, 45 MB in float16) are committed with the code, so
the deployed functions need no downloads and no API keys.

## The app
| Page | What it is for |
|---|---|
| **Overview** | Management dashboard: KPIs, weekly volume by severity, fault-by-city heatmap, repeat failures, triage queue and NMF topics |
| **Triage queue** | Every record classified and ranked by severity, with filters; click a row for the full analysis |
| **Analyse text** | Runs the whole pipeline on one message and shows every stage |
| **Search** | Five retrieval models (Boolean, BM25, TF-IDF, BERT, hybrid) with filters and measured precision |
| **Ask the fleet** | Question answering with cited evidence, a TextRank summary and conversation memory |
| **NLP Lab** | Inside the models: evaluation, attention maps, positional encoding, temperature, word vectors, embedding space, summariser and FSA |

## Syllabus coverage (24CSE154)
| Module | Topic | Where it is used |
|---|---|---|
| M1 | Regular expressions | `entities.py`: plates, readings, dates, cities |
| M1 | Finite-state automaton | `fsa.py`: validates Indian registration numbers with a state trace |
| M1 | Morphological parsing | `morphology.py`: prefixes, roots and inflectional/derivational suffixes |
| M1 | Spelling detection and correction | `spelling.py`: Damerau-Levenshtein against the domain and English vocabularies |
| M1 | POS tagging (rule-based, stochastic, hybrid, unknown words) | `pos_tagger.py`: Brill-style rules, HMM with Viterbi, hybrid, suffix model for unknown words |
| M2 | N-gram LM, perplexity, Laplace, Good-Turing | `language_model.py`: trigram model, Simple Good-Turing (Gale & Sampson); flags unusual text |
| M2 | CFG, CKY, transition-based dependency parsing | `parsing.py`: CKY with unary closure; arc-standard parser; subject-predicate facts |
| M3 | TF-IDF, cosine, PPMI, word2vec-style vectors | `search.py`, `vectors.py`: PPMI + SVD word vectors and neighbours |
| M3 | WSD (Lesk and BERT) | `ambiguity.py`: e.g. "hot" weather vs engine temperature |
| M3 | Naive Bayes, kNN text classification | `ml_classifiers.py`: compared with rules and BERT on held-out data |
| M4 | IR: Boolean, probabilistic (BM25), vector space | `retrieval.py`: inverted index, BM25, TF-IDF, BERT and RRF hybrid |
| M4 | Information extraction, QA, summarisation, topics | `entities.py`, `qa.py`, `summarize.py` (TextRank), `topics.py` (NMF) |
| M5 | Transformers, BERT, attention, positional encoding | `bert.py`: MiniLM-L6 forward pass in NumPy; `transformer_lab.py` |
| M5 | Temperature, coreference, chatbot | `language_model.py` sampling; `coreference.py`; `qa.py` conversation memory |

## Measured results
Trained on 200 labelled records and tested on 44 new phrasings (`data.EVAL_SET`), never seen during training:

| Classifier | Accuracy | Macro-F1 |
|---|---|---|
| Rule-based taxonomy | 84.1% | 0.855 |
| Naive Bayes | 84.1% | 0.851 |
| kNN (TF-IDF) | 79.5% | 0.790 |
| **BERT embeddings + kNN** (used in production) | **97.7%** | **0.977** |
| Weighted ensemble | 93.2% | 0.931 |

Retrieval, precision@5: BERT 0.895, TF-IDF 0.877, hybrid 0.868, BM25 0.732. The NLP Lab page recomputes
these live.

The final decision uses BERT kNN when the nearest labelled record has cosine similarity ≥ 0.40, and the rules
otherwise. A word-sense check runs first, so "it is very hot outside" is not reported as overheating.

### Performance
Measured at the route layer (validation + NLP, no network) with `python3 scripts/benchmark.py`, before and
after the optimisation pass, on the same machine (Apple M1 Pro, Python 3.9, NumPy 2.0). Outputs are unchanged:
all fault decisions, severities and evaluation scores match on every record; sentence vectors differ by < 2e-7.

| Endpoint | Before | After | Speed-up |
|---|---|---|---|
| `analyze`, one text (warm p50) | 23.1 ms | 5.8 ms | 4.0x |
| `analyze`, batch of 50 (warm p50) | 1,585 ms | 280 ms | 5.7x |
| `search` (warm p50) | 14.9 ms | 3.3 ms | 4.5x |
| `ask` (warm p50) | 114 ms | 0.4 ms | 285x |
| Lab: BERT neighbours (warm p50) | 121 ms | 3.0 ms | 40x |
| `analyze` cold start (new serverless instance) | 179 ms | 150 ms | 1.2x |
| BERT encoding throughput | 101 sent/s | 302 sent/s | 3.0x |
| Peak memory (batch + ask + lab) | ~312 MB | ~202 MB | −35% |

What changed: the transformer ran in float64 because one `np.float64` scalar in GELU promoted every layer
(fixed, kept float32); linear-layer weights are stored pre-transposed so each matmul is a plain BLAS GEMM, and
Q/K/V are one fused GEMM; batches are grouped by length to reduce padding; batch requests make one batched
transformer pass; Viterbi is vectorised over tags with precomputed log-probabilities; spelling correction uses a
banded edit distance; `ask` and the Lab reuse precomputed embeddings instead of re-encoding fixed text; the
spelling checker loads only the vocabulary, not the 43 MB weight file.

## How the code is organised
Each file in `api/` is a thin Vercel entry point that points to a route in `fleetiq/routes.py`. Main modules:

| Module | Responsibility |
|---|---|
| `service.py` | Public functions used by the API: `analyze`, `search`, `ask`, `stats`, `records`, `lab` |
| `taxonomy.py` | **Fault catalogue** and ambiguous-word senses. *Edit this file to add a fault or a synonym.* |
| `data.py` | Demo dataset (200 records, manuals, evaluation set). *Replace with a database in production.* |
| `bert.py` | WordPiece tokenizer and MiniLM transformer (checked against the official model) |
| `classifier.py`, `ml_classifiers.py` | Rule-based classifier; Naive Bayes, kNN, BERT and ensemble, with evaluation |
| `retrieval.py`, `search.py` | Inverted index, Boolean, BM25, TF-IDF, BERT and hybrid ranking |
| `analytics.py` | Dashboard figures, duplicate and repeat-failure grouping |
| `validation.py`, `http_utils.py`, `routes.py` | Input rules, hardened HTTP handler, URL routing |

If you change the records in `data.py`, run `python3 scripts/build_embeddings.py` to refresh the precomputed
BERT vectors. If you skip it, they are recomputed at start-up, which is slower but still correct.

## API reference
| Method | Path | Body / query | Returns |
|---|---|---|---|
| POST | `/api/analyze` | `{"text": "..."}` or `{"texts": [...]}` (max 50) | Full analysis: fault, severity, model votes, entities, spelling, POS, parses, WSD, LM, coreference, similar incidents |
| GET/POST | `/api/search` | `q`, optional `model`, `city`, `source`, `category`, `limit` | Ranked records |
| POST | `/api/ask` | `{"question": "...", "context": {...}}` | Answer, summary, evidence, manual procedures, context for follow-ups |
| GET | `/api/stats` | none | Dashboard figures, topics and filter options |
| GET | `/api/records` | optional `severity`, `city`, `category` | Records ranked by severity |
| POST | `/api/lab` | `{"tool": "attention", ...}` (evaluation, attention, positional, generate, neighbours, embeddings, topics, summarize, fsa) | Model internals for the NLP Lab |

Errors are returned as `{"error": "message"}` with a matching HTTP status (400, 404, 405, 413, 415 or 500).

## Security
- **Input validation:** types checked; text limited to 2,000 characters, questions to 300, batches to 50 items,
  request bodies to 64 KB; control characters stripped; filters, models and lab tools accept only known values.
- **Strict request handling:** only the declared HTTP methods are accepted; POST must be `application/json`
  and a JSON object.
- **No information leakage:** clients get generic error messages; details go to the server log only.
  Request bodies are never logged.
- **CORS closed by default:** only same-origin requests unless `ALLOWED_ORIGINS` is set.
- **Security headers:** CSP, HSTS, `X-Frame-Options: DENY`, `nosniff`, Referrer-Policy and Permissions-Policy
  (see `vercel.json`); fonts are self-hosted so the CSP stays strict; API responses are `no-store`.
- **Safe rendering:** React escapes all text; no raw HTML is injected.
- **No secrets and one backend dependency (NumPy).** Precomputed BERT vectors are used only when their SHA-256 fingerprint matches the current records.
- Recommended for production: put the app behind company SSO (Vercel Deployment Protection) and enable
  Vercel Firewall rate limiting on `/api/*`.

## Extending to production
- Replace `fleetiq/data.py` with a database query (for example Postgres) and stream the ~7,500 daily records
  through `POST /api/analyze` (batches of 50).
- Add new faults or synonyms in `fleetiq/taxonomy.py`, and new labelled examples in `data.py`; BERT kNN learns
  from new examples without retraining.
