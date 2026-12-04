"""FleetIQ: NLP engine for TransLogix fleet text.

Module map, in the order text flows through the system:

    text_utils   tokenising, stop words and stemming
    taxonomy     the fault catalogue: canonical names, categories, synonyms
    classifier   text -> canonical fault, category, confidence and severity
    entities     text -> vehicle IDs, cities, readings, components and so on
    ambiguity    vague words ("hot", "stopped", ...) resolved from context
    data         sample records and technical manuals (demo dataset)
    search       TF-IDF search that also matches on meaning (concepts)
    qa           answers plain-English questions from records and manuals
    analytics    dashboard figures and repeat-failure groups
    service      the public functions the API calls (analyze, search, ask, stats)
    validation   checks applied to every API input
    http_utils   the shared, hardened HTTP handler behind every endpoint
    routes       maps each URL to its function

Only the standard library is used, so there is nothing to install.
"""
