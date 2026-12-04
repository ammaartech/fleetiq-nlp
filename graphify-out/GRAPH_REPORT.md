# Graph Report - NLP  (2026-12-04)

## Corpus Check
- 59 files · ~66,014 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 4 file(s) not represented in the graph (top: (none) 1, .npz 1, .npy 1)

## Summary
- 557 nodes · 1358 edges · 17 communities (11 shown, 6 thin omitted)
- Extraction: 99% EXTRACTED · 1% INFERRED · 0% AMBIGUOUS · INFERRED: 13 edges (avg confidence: 0.89)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c103a37e`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- service.py
- App.jsx
- JsonApiHandler
- pos_tagger.py
- analytics.py
- benchmark.py
- language_model.py
- spelling.py
- package.json
- ApiSecurityTests
- embed
- TfidfKnn
- bert.py
- TfidfIndex
- vercel.json
- CLAUDE.md
- .claude/CLAUDE.md

## God Nodes (most connected - your core abstractions)
1. `JsonApiHandler` - 26 edges
2. `ErrorBox()` - 22 edges
3. `Panel()` - 21 edges
4. `stems()` - 20 edges
5. `embed()` - 19 edges
6. `_analyze_corrected()` - 19 edges
7. `Mod()` - 19 edges
8. `ApiError` - 18 edges
9. `Loading()` - 18 edges
10. `lab()` - 16 edges

## Surprising Connections (you probably didn't know these)
- `How the code is organised` --references--> `lab()`  [INFERRED]
  README.md → fleetiq/service.py
- `How the code is organised` --references--> `analyze()`  [INFERRED]
  README.md → fleetiq/service.py
- `How the code is organised` --references--> `stats()`  [INFERRED]
  README.md → fleetiq/service.py
- `How the code is organised` --references--> `records()`  [INFERRED]
  README.md → fleetiq/service.py
- `warm()` --calls--> `resolve()`  [EXTRACTED]
  scripts/benchmark.py → fleetiq/routes.py

## Import Cycles
- None detected.

## Communities (17 total, 6 thin omitted)

### Community 0 - "service.py"
Cohesion: 0.05
Nodes (38): detect_ambiguity(), _gloss_vectors(), _lesk_scores(), says_not_a_fault(), classify(), triage(), _alternation(), extract_entities() (+30 more)

### Community 1 - "App.jsx"
Cohesion: 0.12
Nodes (57): react, api, App(), PAGES, readHash(), RecordDrawer(), TITLES, BarList() (+49 more)

### Community 2 - "JsonApiHandler"
Cohesion: 0.06
Nodes (23): handler, handler, handler, handler, handler, handler, run(), _symbol() (+15 more)

### Community 3 - "pos_tagger.py"
Cohesion: 0.08
Nodes (26): heads(), _compatible(), resolve(), bracketed(), _build(), cky_parse(), _decide(), dependency_parse() (+18 more)

### Community 4 - "analytics.py"
Cohesion: 0.05
Nodes (26): _city_by_category(), dashboard_stats(), duplicate_groups(), list_records(), _public(), _weekly_volume(), _stats(), analyze() (+18 more)

### Community 5 - "benchmark.py"
Cohesion: 0.31
Nodes (5): cold(), compare(), main(), run_all(), warm()

### Community 7 - "spelling.py"
Cohesion: 0.11
Nodes (16): _known(), _known_or_prefixed(), parse(), parse_text(), _root_candidates(), _strip_prefix(), _bounded_edit_distance(), correct_text() (+8 more)

### Community 8 - "package.json"
Cohesion: 0.09
Nodes (25): dependencies, @fontsource/barlow-condensed@^5.3.0, @fontsource/ibm-plex-mono@^5.3.0, @fontsource/ibm-plex-sans@^5.3.0, react@^18.3.1, react-dom@^18.3.1, devDependencies, vite@^5.4.11 (+17 more)

### Community 10 - "embed"
Cohesion: 0.06
Nodes (24): embed(), model(), _generate_records(), generate(), good_turing_table(), model(), normalise(), score() (+16 more)

### Community 12 - "bert.py"
Cohesion: 0.09
Nodes (8): cosine(), _gelu(), _layer_norm(), MiniLM, _softmax(), tokenizer(), WordPieceTokenizer, WordVectors

### Community 17 - "vercel.json"
Cohesion: 0.33
Nodes (5): excludeFiles, functions, api/*.py, headers, $schema

## Knowledge Gaps
- **6 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `JsonApiHandler` connect `JsonApiHandler` to `ApiSecurityTests`, `analytics.py`?**
  _High betweenness centrality (0.040) - this node is a cross-community bridge._
- **Should `service.py` be split into smaller, more focused modules?**
  _Cohesion score 0.05115758028379388 - nodes in this community are weakly interconnected._
- **Why does `NgramModel` connect `language_model.py` to `embed`?**
  _High betweenness centrality (0.034) - this node is a cross-community bridge._
- **Should `App.jsx` be split into smaller, more focused modules?**
  _Cohesion score 0.1158953722334004 - nodes in this community are weakly interconnected._
- **Why does `ApiSecurityTests` connect `ApiSecurityTests` to `analytics.py`?**
  _High betweenness centrality (0.031) - this node is a cross-community bridge._
- **Should `JsonApiHandler` be split into smaller, more focused modules?**
  _Cohesion score 0.05672926447574335 - nodes in this community are weakly interconnected._
- **Should `pos_tagger.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07624113475177305 - nodes in this community are weakly interconnected._