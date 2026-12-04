import React, { useCallback, useEffect, useRef, useState } from 'react';
import { api } from './api.js';
import { ErrorBox, Loading, Plate, Sev, TipProvider } from './components/ui.jsx';
import Analyze, { AnalysisView } from './pages/Analyze.jsx';
import Ask from './pages/Ask.jsx';
import Lab from './pages/Lab.jsx';
import Overview from './pages/Overview.jsx';
import Records from './pages/Records.jsx';
import Search from './pages/Search.jsx';

const PAGES = [
  { id: 'overview', label: 'Overview', icon: '◧', hint: 'Management dashboard' },
  { id: 'records', label: 'Triage queue', icon: '☰', hint: 'All records, most urgent first' },
  { id: 'analyze', label: 'Analyse text', icon: '⌁', hint: 'Full NLP pipeline on one message' },
  { id: 'search', label: 'Search', icon: '⌕', hint: 'Boolean, BM25, TF-IDF, BERT, hybrid' },
  { id: 'ask', label: 'Ask the fleet', icon: '✦', hint: 'Q&A chatbot with memory' },
  { id: 'lab', label: 'NLP Lab', icon: '⚗', hint: 'Attention, embeddings, evaluation' },
];
const TITLES = {
  overview: ['Fleet intelligence', 'What needs attention across 6 cities, from 7,500 daily text records'],
  records: ['Triage queue', 'Every record classified and ranked by severity'],
  analyze: ['Analyse text', 'Every syllabus component, Modules 1 to 5, on a single message'],
  search: ['Search records', 'Five retrieval models over the maintenance history'],
  ask: ['Ask the fleet', 'Question answering with cited evidence and conversation memory'],
  lab: ['NLP Lab', 'Inside the models: evaluation, attention, positional encoding, embeddings'],
};

function readHash() {
  const [page, qs] = window.location.hash.replace(/^#\/?/, '').split('?');
  const params = Object.fromEntries(new URLSearchParams(qs || ''));
  return { page: PAGES.some((p) => p.id === page) ? page : 'overview', params };
}

export default function App() {
  const [route, setRoute] = useState(readHash);
  const [record, setRecord] = useState(null);
  const [global, setGlobal] = useState('');
  const searchRef = useRef(null);

  useEffect(() => {
    const onHash = () => setRoute(readHash());
    window.addEventListener('hashchange', onHash);
    const onKey = (e) => {
      if (e.key === '/' && !['INPUT', 'TEXTAREA', 'SELECT'].includes(document.activeElement?.tagName)) { e.preventDefault(); searchRef.current?.focus(); }
      if (e.key === 'Escape') setRecord(null);
    };
    window.addEventListener('keydown', onKey);
    return () => { window.removeEventListener('hashchange', onHash); window.removeEventListener('keydown', onKey); };
  }, []);

  const go = useCallback((page, params = {}) => {
    const qs = new URLSearchParams(Object.entries(params).filter(([, v]) => v !== undefined && v !== '')).toString();
    window.location.hash = `/${page}${qs ? `?${qs}` : ''}`;
  }, []);

  const submitGlobal = (mode) => {
    if (!global.trim()) return;
    go(mode, { q: global.trim(), t: Date.now() });
    setGlobal('');
  };

  const { page, params } = route;
  const [title, subtitle] = TITLES[page];
  const props = { openRecord: setRecord, go, initial: params };

  return (
    <TipProvider>
      <div className="shell">
        <aside className="sidebar">
          <div className="brand"><span className="brand-mark">FQ</span><div><b>FleetIQ</b><small>TransLogix Fleet Services</small></div></div>
          <nav aria-label="Main">
            {PAGES.map((p) => (
              <a key={p.id} href={`#/${p.id}`} className={page === p.id ? 'active' : ''} aria-current={page === p.id ? 'page' : undefined}>
                <span className="nav-icon" aria-hidden>{p.icon}</span><span><b>{p.label}</b><small>{p.hint}</small></span>
              </a>
            ))}
          </nav>
          <div className="sidebar-foot">
            <div className="syllabus">
              <span className="mod mod-1">M1 Word level</span><span className="mod mod-2">M2 N-grams · parsing</span>
              <span className="mod mod-3">M3 Semantics · BERT</span><span className="mod mod-4">M4 Retrieval</span><span className="mod mod-5">M5 Transformers</span>
            </div>
            <small>10,000 vehicles · Bengaluru · Chennai · Hyderabad · Mumbai · Pune · Delhi</small>
          </div>
        </aside>

        <div className="main">
          <header className="topbar">
            <div className="title"><h1>{title}</h1><p>{subtitle}</p></div>
            <div className="global-search">
              <input ref={searchRef} value={global} onChange={(e) => setGlobal(e.target.value)} maxLength={300}
                onKeyDown={(e) => e.key === 'Enter' && submitGlobal('search')} placeholder="Search records or ask a question…  ( / )" aria-label="Search or ask" />
              <button onClick={() => submitGlobal('search')}>Search</button>
              <button className="primary" onClick={() => submitGlobal('ask')}>Ask</button>
            </div>
          </header>
          <main className="content">
            {page === 'overview' && <Overview {...props} />}
            {page === 'records' && <Records key={params.severity || 'all'} {...props} />}
            {page === 'analyze' && <Analyze {...props} />}
            {page === 'search' && <Search {...props} />}
            {page === 'ask' && <Ask {...props} />}
            {page === 'lab' && <Lab {...props} />}
          </main>
        </div>
        {record && <RecordDrawer record={record} onClose={() => setRecord(null)} />}
      </div>
    </TipProvider>
  );
}

function RecordDrawer({ record, onClose }) {
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    setRes(null); setError('');
    api.analyze(record.text).then((r) => alive && setRes(r)).catch((e) => alive && setError(e.message));
    return () => { alive = false; };
  }, [record.text]);
  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside className="drawer" onClick={(e) => e.stopPropagation()} role="dialog" aria-label={`Record ${record.id}`}>
        <header className="drawer-head">
          <div>
            <div className="eyebrow">{record.id} · {record.source} · {record.date}</div>
            <h2>{record.faultName || 'Record'}</h2>
            <div className="row">{record.severity && <Sev s={record.severity} />}<Plate id={record.vehicleId} /><span className="muted">{record.city}{record.cargo ? ` · ${record.cargo}` : ''}</span></div>
          </div>
          <button className="ghost" onClick={onClose} aria-label="Close">✕</button>
        </header>
        <blockquote className="record-text">“{record.text}”</blockquote>
        <ErrorBox error={error} />
        {!res && !error && <Loading label="Analysing record…" />}
        {res && <AnalysisView res={res} compact openRecord={() => {}} />}
      </aside>
    </div>
  );
}
