# FleetIQ: NLP Fleet Intelligence System

Built for **TransLogix Fleet Services**. FleetIQ reads unstructured fleet text (driver complaints, technician
reports, maintenance records, vehicle alerts, accident reports, customer complaints, service-centre notes and
technical manuals) and turns it into structured, searchable information.

| Layer | Technology | Folder |
|---|---|---|
| Frontend | React + Vite (JavaScript, UI only) | `src/` |
| API | Python serverless functions on Vercel | `api/` |
| NLP engine | Python, standard library only (nothing to install) | `fleetiq/` |
| Tests | Python `unittest` | `tests/` |

## Quick start (local)
Requires Node 18+ and Python 3.9+.
```bash
npm install
npm run api      # terminal 1: Python API on http://127.0.0.1:8000
npm run dev      # terminal 2: UI on http://localhost:5173 (calls to /api go to the Python API)
npm test         # run the test suite
```

## Deploy to Vercel
1. Push this repository to GitHub.
2. In Vercel choose **Add New → Project**, import the repo, and click **Deploy**.
   The framework (Vite) and the Python functions in `api/` are detected automatically.
3. No environment variables are required. Optional: `ALLOWED_ORIGINS` (comma-separated) if another website
   must call the API from a browser.

## How the code is organised
Text flows through these modules in `fleetiq/`:

| Module | Responsibility |
|---|---|
| `text_utils.py` | Tokenising, stop words, stemming |
| `taxonomy.py` | **Fault catalogue.** Canonical names, categories, severities and synonyms. *Edit this file to add a fault or a new way of describing one.* |
| `classifier.py` | Text → canonical fault, category, confidence, severity and recommended action |
| `entities.py` | Extracts vehicle ID, city, temperature, voltage, distance, date, cargo, component and repair action |
| `ambiguity.py` | Flags vague words (hot, stopped, leak, noise…) and resolves them from context |
| `data.py` | Demo dataset: 200 records and 8 manual passages. *Replace this with a database in production.* |
| `search.py` | TF-IDF search that also matches on meaning (concept expansion) |
| `qa.py` | Answers questions with cited evidence and the relevant manual procedure |
| `analytics.py` | Dashboard figures, duplicate and repeat-failure grouping |
| `service.py` | Public functions used by the API: `analyze`, `search`, `ask`, `stats` |
| `validation.py` | Input rules and size limits |
| `http_utils.py` | Shared, hardened HTTP handler |
| `routes.py` | URL → function mapping (shared by Vercel and the local dev server) |

Each file in `api/` is a thin Vercel entry point that points to a route in `fleetiq/routes.py`.

## How each business problem is solved
| Business problem | Technique |
|---|---|
| Manual reading of driver complaints | Automatic classification and severity triage with a recommended action |
| Different words for the same fault | Synonym and phrase normalisation to a standard fault name, plus stemming |
| Duplicate problem records | Grouping by vehicle and standard fault, across all sources and wordings |
| Incorrect identification of technical terms | Component dictionary entity recognition |
| Ambiguous words | Context-based word-sense resolution |
| Locating similar historical incidents | Search by meaning (TF-IDF plus concept tokens) |
| Poor information retrieval | Ranked search with city, source and category filters |
| Manual extraction of vehicle details | Pattern-based extraction of registration numbers, readings, cities and dates |
| No question-answering facility | Question understanding, then retrieval, then an answer built from the data, with sources cited |

## API reference
| Method | Path | Body / query | Returns |
|---|---|---|---|
| POST | `/api/analyze` | `{"text": "..."}` or `{"texts": ["...", ...]}` (max 50) | Fault, category, confidence, entities, ambiguity, severity, similar incidents |
| GET/POST | `/api/search` | `q`, optional `city`, `source`, `category`, `limit` (1–50) | Ranked records |
| GET/POST | `/api/ask` | `question` | Answer, evidence records, manual procedures |
| GET | `/api/stats` | none | Dashboard figures and filter options |

Errors are returned as `{"error": "message"}` with a matching HTTP status (400, 404, 405, 413, 415 or 500).

## Security
- **Input validation:** types checked; text limited to 2,000 characters, questions to 300, batches to 50 items,
  request bodies to 64 KB; control characters stripped; filters accept only known values.
- **Strict request handling:** only the declared HTTP methods are accepted; POST must be `application/json`
  and a JSON object.
- **No information leakage:** clients get generic error messages; details go to the server log only.
  Request bodies are never logged.
- **CORS closed by default:** only same-origin requests unless `ALLOWED_ORIGINS` is set.
- **Security headers:** CSP, HSTS, `X-Frame-Options: DENY`, `nosniff`, Referrer-Policy and Permissions-Policy
  (see `vercel.json`); API responses are `no-store`.
- **Safe rendering:** React escapes all text; no raw HTML is injected.
- **No secrets and no third-party Python dependencies**, so there is no supply-chain exposure in the backend.
- Recommended for production: put the app behind company SSO (Vercel Deployment Protection) and enable
  Vercel Firewall rate limiting on `/api/*`.

## Extending to production
- Replace `fleetiq/data.py` with a database query (for example Postgres) and stream the ~7,500 daily records
  through `POST /api/analyze`.
- Add new faults or synonyms in `fleetiq/taxonomy.py`.
- Search can later be upgraded to embeddings without changing the API contract.
