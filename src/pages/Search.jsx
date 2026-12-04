import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { ErrorBox, Loading, Mod, Panel, Plate, Segmented, Sev, useAsync } from '../components/ui.jsx';

const MODELS = [['hybrid', 'Hybrid (RRF)'], ['bert', 'BERT dense'], ['bm25', 'BM25'], ['tfidf', 'TF-IDF'], ['boolean', 'Boolean']];
const HINTS = {
  hybrid: 'Reciprocal rank fusion of BM25 + TF-IDF + BERT: robust to wording and exact IDs.',
  bert: 'Dense retrieval: MiniLM sentence embeddings, so it matches meaning even with no shared words.',
  bm25: 'Probabilistic model (Okapi BM25): keyword relevance with length normalisation.',
  tfidf: 'Vector space model: TF-IDF cosine plus fault-concept expansion.',
  boolean: 'Boolean model on an inverted index. Use AND, OR, NOT and parentheses: brake AND (pads OR fluid) NOT replaced',
};

export default function Search({ initial, openRecord }) {
  const stats = useAsync(api.stats, []);
  const evaluation = useAsync(() => api.lab('evaluation'), []);
  const [q, setQ] = useState(initial?.q || 'motor getting heated');
  const [model, setModel] = useState('hybrid');
  const [filters, setFilters] = useState({ city: '', source: '', category: '' });
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);

  const run = async (query = q, m = model, f = filters) => {
    setLoading(true); setError('');
    try { setRes(await api.search(query, { model: m, ...Object.fromEntries(Object.entries(f).filter(([, v]) => v)) })); }
    catch (e) { setError(e.message); setRes(null); }
    setLoading(false);
  };
  useEffect(() => { if (initial?.q) setQ(initial.q); run(initial?.q || q); }, [initial?.q]); // eslint-disable-line react-hooks/exhaustive-deps

  const meta = stats.data?.meta;
  const evalRows = evaluation.data?.retrieval.scores;
  return (
    <div className="page">
      <div className="grid">
        <Panel span={12} className="searchbar-panel">
          <div className="row">
            <input className="big-input" value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} placeholder="Describe a problem, a vehicle number or a Boolean query…" aria-label="Search query" maxLength={300} />
            <button className="primary" onClick={() => run()}>Search</button>
          </div>
          <div className="row wrap">
            <Segmented label="Retrieval model" value={model} onChange={(m) => { setModel(m); run(q, m); }} options={MODELS} />
            {meta && [['city', meta.cities, 'All cities'], ['source', meta.sources, 'All sources'], ['category', meta.categories, 'All categories']].map(([k, opts, all]) => (
              <select key={k} value={filters[k]} aria-label={k} onChange={(e) => { const f = { ...filters, [k]: e.target.value }; setFilters(f); run(q, model, f); }}>
                <option value="">{all}</option>{opts.map((o) => <option key={o}>{o}</option>)}
              </select>
            ))}
          </div>
          <p className="muted small"><Mod m={4}>{model}</Mod> {HINTS[model]}</p>
        </Panel>

        <Panel title={res ? `${res.total} matching records${res.expandedConcepts.length ? ` · expanded with “${res.expandedConcepts.join(', ')}”` : ''}` : 'Results'} span={9}>
          <ErrorBox error={error} />
          {loading && <Loading />}
          {res && !loading && (res.results.length ? (
            <table className="table">
              <thead><tr><th>Severity</th><th>Record</th><th>Vehicle</th><th>Standard fault</th><th>Score</th></tr></thead>
              <tbody>{res.results.map((r) => (
                <tr key={r.id} className="clickable" onClick={() => openRecord(r)}>
                  <td><Sev s={r.severity} /></td>
                  <td>{r.text}<div className="muted small">{r.source} · {r.city} · {r.date} · {r.id}</div></td>
                  <td><Plate id={r.vehicleId} /></td><td>{r.faultName}</td><td className="num">{r.score}</td>
                </tr>))}
              </tbody>
            </table>) : <p className="empty">No records match. Try the BERT model for meaning-based search.</p>)}
        </Panel>

        <Panel title="Which model retrieves best?" tag={<Mod m={4}>evaluation</Mod>} span={3}>
          {evalRows ? (
            <>
              <table className="table small"><thead><tr><th>Model</th><th>P@5</th><th>MRR</th></tr></thead>
                <tbody>{evalRows.map((r) => <tr key={r.model}><td>{r.model}</td><td className="num">{r.precisionAt5.toFixed(2)}</td><td className="num">{r.mrr.toFixed(2)}</td></tr>)}</tbody></table>
              <p className="muted small">Measured on 44 new phrasings: a record counts as relevant when it describes the same fault.</p>
            </>
          ) : <Loading />}
        </Panel>
      </div>
    </div>
  );
}
