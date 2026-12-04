# FleetIQ — NLP Fleet Intelligence System (TransLogix Fleet Services)

Understands, classifies, searches, retrieves and extracts information from unstructured fleet text
(driver complaints, technician reports, maintenance records, alerts, accident reports, customer complaints,
service-centre notes and technical manuals).

**Stack:** React + Vite frontend · Vercel Serverless Functions (Node.js) in `/api` · pure-JS NLP engine in `/lib` (no paid API, no DB).

## How each business problem is solved
| Business problem | NLP technique | Where |
|---|---|---|
| Manual reading of complaints → delayed response | Auto-classification + severity triage with a recommended action | `classify()`, `triage()` |
| Different words for the same fault → duplicates | Synonym/phrase normalization to a **standard fault name** + stemming; duplicate grouping by vehicle + fault | `FAULTS`, `duplicates()` |
| Incorrect identification of technical terms | Component dictionary NER (radiator, alternator, clutch plate…) | `extractEntities()` |
| Ambiguous words | Context-based word-sense resolution (hot, stopped, leak, noise, light, smoke…) | `detectAmbiguity()` |
| Difficulty locating similar incidents | TF-IDF cosine similarity + concept expansion (search by meaning) | `search()` |
| Poor information retrieval | Filters by city / source / category + ranking by relevance | `/api/search` |
| Manual extraction of vehicle details | Regex NER: vehicle registration, temperature, voltage, distance, date, city, cargo, repair action | `extractEntities()` |
| No question-answering facility | Question understanding (city/vehicle/fault/intent) → retrieval → extractive answer with cited evidence + manual procedure | `ask()` |

## API
- `POST /api/analyze` `{ "text": "..." }` or `{ "texts": [...] }`
- `POST /api/search` `{ "q": "...", "city": "", "source": "", "category": "" }`
- `POST /api/ask` `{ "question": "..." }`
- `GET  /api/stats`

## Run locally
```bash
npm install
npm run dev      # UI at http://localhost:5173 (engine runs in-browser when API is absent)
npm test         # engine smoke test
```

## Deploy on Vercel
Push to GitHub → Vercel → **Add New Project** → import repo → Framework preset **Vite** (auto-detected) → Deploy.
No environment variables needed. `/api/*.js` are deployed automatically as serverless functions.

## Extending to production
Swap `lib/data.js` for a DB (Postgres/Supabase), stream the 7,500 daily records into `/api/analyze`,
and optionally upgrade search to embeddings and QA to an LLM; the API contract stays the same.
