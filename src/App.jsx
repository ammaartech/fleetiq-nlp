import React, { useEffect, useState } from 'react';
import { api } from './api.js';

const TABS = ['Analyze', 'Search', 'Ask', 'Dashboard'];
const SAMPLES = [
  'Motor is getting heated again near Pune, vehicle MH-12-AB-4521, after travelling 50 km.',
  'Temperature indicator has crossed the red mark, coolant is boiling. KA 01 XY 7788',
  'Battery voltage is below normal (11.4V) on TS07CD1290 in Hyderabad.',
  'Brakes are not working properly, pedal feels spongy. Carrying pharma consignment to Chennai.',
  'Vehicle stopped suddenly on highway near Delhi, engine died.',
  'It is very hot outside today, waiting at Mumbai depot.',
];
const SEV_COLOR = { Critical: '#d6336c', High: '#f08c00', Medium: '#e9b10a', Low: '#2f9e44', Info: '#868e96' };

export default function App() {
  const [tab, setTab] = useState('Analyze');
  return (
    <div className="app">
      <header>
        <div className="brand"><span className="logo">◆</span> FleetIQ <small>NLP Fleet Intelligence · TransLogix Fleet Services</small></div>
        <nav>{TABS.map((t) => <button key={t} className={t === tab ? 'on' : ''} onClick={() => setTab(t)}>{t}</button>)}</nav>
      </header>
      <main>
        {tab === 'Analyze' && <Analyze />}
        {tab === 'Search' && <Search />}
        {tab === 'Ask' && <Ask />}
        {tab === 'Dashboard' && <Dashboard />}
      </main>
      <footer>10,000 vehicles · 6 cities · ~7,500 text records/day — classification, normalization, NER, ambiguity resolution, semantic search & QA</footer>
    </div>
  );
}

const ErrorBox = ({ error }) => (error ? <div className="error">⚠ {error}</div> : null);

// Runs an API call, storing the result or a readable error message.
async function guarded(setError, call) {
  setError('');
  try { return await call(); } catch (e) { setError(e.message); return null; }
}

const Sev = ({ s }) => <span className="sev" style={{ background: SEV_COLOR[s] || '#868e96' }}>{s}</span>;

function Highlight({ text, entities }) {
  const parts = []; let i = 0;
  for (const e of entities) {
    if (e.start > i) parts.push(text.slice(i, e.start));
    parts.push(<mark key={e.start} className={`ent ${e.type}`} title={`${e.type}: ${e.value}`}>{text.slice(e.start, e.end)}<sub>{e.type}</sub></mark>);
    i = e.end;
  }
  parts.push(text.slice(i));
  return <p className="hl">{parts}</p>;
}

function Analyze() {
  const [text, setText] = useState(SAMPLES[0]);
  const [res, setRes] = useState(null);
  const [batch, setBatch] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const run = async (t = text) => { setLoading(true); setBatch(null); setRes(await guarded(setError, () => api.analyze(t))); setLoading(false); };
  const runBatch = async () => {
    setLoading(true); setRes(null);
    const lines = text.split('\n').map((s) => s.trim()).filter(Boolean);
    const data = await guarded(setError, () => api.analyzeBatch(lines));
    setBatch(data?.results || null); setLoading(false);
  };
  return (
    <section>
      <h2>Analyze unstructured text</h2>
      <p className="muted">Paste a driver message, technician note, alert, or complaint. One per line for batch mode.</p>
      <textarea rows={4} value={text} onChange={(e) => setText(e.target.value)} />
      <div className="row">
        <button className="primary" onClick={() => run()} disabled={loading}>Analyze</button>
        <button onClick={runBatch} disabled={loading}>Batch (one per line)</button>
        <button onClick={() => setText(SAMPLES.join('\n'))}>Load all samples</button>
      </div>
      <div className="chips">{SAMPLES.map((s) => <button key={s} className="chip" onClick={() => { setText(s); run(s); }}>{s.slice(0, 42)}…</button>)}</div>
      <ErrorBox error={error} />

      {res && (
        <div className="grid2">
          <div className="card">
            <h3>Entities (NER)</h3>
            <Highlight text={res.text} entities={res.entities} />
            <table><tbody>{res.entities.map((e, i) => <tr key={i}><td><code>{e.type}</code></td><td>{e.value}</td></tr>)}</tbody></table>
            {!res.entities.length && <p className="muted">No entities found.</p>}
          </div>
          <div className="card">
            <h3>Classification & triage</h3>
            <div className="big">{res.canonicalFault} <Sev s={res.severity.label} /></div>
            <p>Category: <b>{res.category}</b> · Confidence: <b>{Math.round(res.confidence * 100)}%</b></p>
            <p className="muted">Evidence: {res.evidence.map((e) => <code key={e}>{e}</code>)}</p>
            {res.secondary.length > 0 && <p>Also mentions: {res.secondary.map((s) => s.name).join(', ')}</p>}
            <p className="action">➜ {res.severity.action}</p>
            <h3>Ambiguity check</h3>
            {res.ambiguity.length ? res.ambiguity.map((a) => <p key={a.word}><code>{a.word}</code> — {a.note}{a.options.length > 0 && <span className="muted"> (possible: {a.options.join(' / ')})</span>}</p>) : <p className="muted">No ambiguous terms.</p>}
          </div>
          <div className="card span2">
            <h3>Similar historical incidents</h3>
            <Results rows={res.similar} />
          </div>
          <div className="card span2 muted small">Normalized tokens: {res.normalized.stems.join(' · ')} — processed by the Python NLP API</div>
        </div>
      )}
      {batch && (
        <div className="card">
          <h3>Batch results — {batch.length} records</h3>
          <table><thead><tr><th>Text</th><th>Standard fault</th><th>Category</th><th>Vehicle</th><th>Severity</th></tr></thead>
            <tbody>{batch.map((r, i) => <tr key={i}><td>{r.text}</td><td><b>{r.canonicalFault}</b></td><td>{r.category}</td><td>{r.entities.find((e) => e.type === 'VEHICLE_ID')?.value || '—'}</td><td><Sev s={r.severity.label} /></td></tr>)}</tbody>
          </table>
        </div>
      )}
    </section>
  );
}

function Results({ rows }) {
  if (!rows?.length) return <p className="muted">No matching records.</p>;
  return (
    <table>
      <thead><tr><th>ID</th><th>Date</th><th>Source</th><th>City</th><th>Vehicle</th><th>Text</th><th>Standard fault</th>{rows[0].score !== undefined && <th>Score</th>}</tr></thead>
      <tbody>{rows.map((r) => (
        <tr key={r.id}><td><code>{r.id}</code></td><td>{r.date}</td><td>{r.source}</td><td>{r.city}</td><td>{r.vehicleId}</td><td>{r.text}</td><td>{r.faultName}</td>{r.score !== undefined && <td>{r.score}</td>}</tr>
      ))}</tbody>
    </table>
  );
}

function useMeta() {
  const [meta, setMeta] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => { guarded(setError, api.stats).then(setMeta); }, []);
  return [meta, error];
}

function Search() {
  const [stats] = useMeta();
  const [error, setError] = useState('');
  const [q, setQ] = useState('motor getting heated');
  const [f, setF] = useState({ city: '', source: '', category: '' });
  const [res, setRes] = useState(null);
  const run = async () => setRes(await guarded(setError, () => api.search(q, Object.fromEntries(Object.entries(f).filter(([, v]) => v)))));
  useEffect(() => { run(); }, [f]);
  const meta = stats?.meta;
  return (
    <section>
      <h2>Search by meaning across historical records</h2>
      <p className="muted">Searches by meaning: "motor getting heated" also finds "coolant boiling", "red mark", and "radiator replaced".</p>
      <div className="row">
        <input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} placeholder="Describe the problem…" />
        <button className="primary" onClick={run}>Search</button>
      </div>
      {meta && <div className="row">
        {[['city', meta.cities], ['source', meta.sources], ['category', meta.categories]].map(([k, opts]) => (
          <select key={k} value={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.value })}>
            <option value="">All {k === 'city' ? 'cities' : k === 'category' ? 'categories' : 'sources'}</option>
            {opts.map((o) => <option key={o}>{o}</option>)}
          </select>
        ))}
      </div>}
      <ErrorBox error={error} />
      {res && <div className="card">
        <p>{res.results.length} results{res.expandedConcepts.length > 0 && <> · query expanded with concept <b>{res.expandedConcepts.join(', ')}</b></>}</p>
        <Results rows={res.results} />
      </div>}
    </section>
  );
}

const QUESTIONS = [
  'Which Chennai vehicles had repeated overheating and what fixed it?',
  'How do I inspect the radiator?',
  'What brake problems were reported in Mumbai?',
  'Show battery issues in Bengaluru',
  'Which deliveries were delayed due to breakdown?',
];

function Ask() {
  const [q, setQ] = useState(QUESTIONS[0]);
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const run = async (x = q) => setRes(await guarded(setError, () => api.ask(x)));
  return (
    <section>
      <h2>Ask the fleet</h2>
      <p className="muted">Ask a question in plain English. Answers are built from maintenance history and technical manuals, with sources cited.</p>
      <div className="row">
        <input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} />
        <button className="primary" onClick={() => run()}>Ask</button>
      </div>
      <div className="chips">{QUESTIONS.map((x) => <button key={x} className="chip" onClick={() => { setQ(x); run(x); }}>{x}</button>)}</div>
      <ErrorBox error={error} />
      {res && <>
        <div className="card">
          <p className="muted small">Understood → city: <b>{res.understood.city || 'any'}</b> · vehicle: <b>{res.understood.vehicle || 'any'}</b> · fault: <b>{res.understood.fault || 'any'}</b> · intent: <b>{res.understood.intent}</b></p>
          <div className="answer">{res.answer.split('\n').map((l, i) => <p key={i}>{l}</p>)}</div>
        </div>
        <div className="card"><h3>Evidence (source records)</h3><Results rows={res.evidence} /></div>
        {res.manuals.map((m) => <div className="card" key={m.id}><h3>📘 {m.title} <code>{m.id}</code></h3><p>{m.text}</p></div>)}
      </>}
    </section>
  );
}

function Bars({ data, color = '#3b5bdb' }) {
  const rows = Object.entries(data).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...rows.map((r) => r[1]), 1);
  return <div className="bars">{rows.map(([k, v]) => (
    <div key={k} className="bar"><span className="lbl">{k}</span><span className="track"><span style={{ width: `${(v / max) * 100}%`, background: SEV_COLOR[k] || color }} /></span><span className="val">{v}</span></div>
  ))}</div>;
}

function Dashboard() {
  const [s, error] = useMeta();
  if (error) return <ErrorBox error={error} />;
  if (!s) return <p>Loading…</p>;
  return (
    <section>
      <h2>Fleet intelligence dashboard</h2>
      <div className="kpis">
        <div className="kpi"><b>{s.total}</b><span>records analyzed</span></div>
        <div className="kpi"><b>{Object.keys(s.byFault).length}</b><span>standard fault types</span></div>
        <div className="kpi"><b>{s.duplicateGroups}</b><span>duplicate / repeat groups</span></div>
        <div className="kpi"><b>{(s.bySeverity.Critical || 0) + (s.bySeverity.High || 0)}</b><span>high + critical</span></div>
      </div>
      <div className="grid2">
        <div className="card"><h3>By category</h3><Bars data={s.byCategory} /></div>
        <div className="card"><h3>By standard fault</h3><Bars data={s.byFault} color="#0c8599" /></div>
        <div className="card"><h3>By city</h3><Bars data={s.byCity} color="#7048e8" /></div>
        <div className="card"><h3>By severity</h3><Bars data={s.bySeverity} /></div>
        <div className="card span2"><h3>Repeat failures (same vehicle + same fault, merged from different wordings)</h3>
          <table><thead><tr><th>Vehicle</th><th>City</th><th>Fault</th><th>Reports</th><th>Sources</th><th>Sample wording</th></tr></thead>
            <tbody>{s.topRepeat.map((g) => <tr key={g.vehicleId + g.fault}><td><b>{g.vehicleId}</b></td><td>{g.city}</td><td>{g.fault}</td><td>{g.count}</td><td>{g.sources.join(', ')}</td><td className="small">{g.records.slice(0, 3).map((r) => <div key={r.id}>“{r.text}”</div>)}</td></tr>)}</tbody>
          </table>
        </div>
        <div className="card span2"><h3>Recent records</h3>
          <table><tbody>{s.recent.map((r) => <tr key={r.id}><td>{r.date}</td><td>{r.source}</td><td>{r.text}</td><td>{r.faultName}</td><td><Sev s={r.severity} /></td></tr>)}</tbody></table>
        </div>
      </div>
    </section>
  );
}
