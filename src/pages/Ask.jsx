import React, { useEffect, useRef, useState } from 'react';
import { api } from '../api.js';
import { ErrorBox, Loading, Mod, Panel, Plate } from '../components/ui.jsx';

const STARTERS = [
  'Which Chennai vehicles had repeated overheating?',
  'What fixed them?',
  'And in Pune?',
  'How do I inspect the radiator?',
  'Show brake problems in Mumbai',
  'Which deliveries were delayed?',
];

export default function Ask({ initial, openRecord }) {
  const [turns, setTurns] = useState([]);
  const [q, setQ] = useState('');
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const endRef = useRef(null);
  const context = turns.length ? turns[turns.length - 1].res.understood : null;

  const send = async (question = q) => {
    if (!question.trim()) return;
    setLoading(true); setError(''); setQ('');
    try {
      const res = await api.ask(question, context ? { city: context.city, fault: context.fault, vehicle: context.vehicle } : undefined);
      setTurns((t) => [...t, { question, res }]);
    } catch (e) { setError(e.message); }
    setLoading(false);
  };
  useEffect(() => { if (initial?.q) send(initial.q); }, [initial?.q]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }); }, [turns, loading]);

  return (
    <div className="page ask">
      <div className="chat">
        {turns.length === 0 && (
          <div className="chat-empty">
            <h2>Ask the fleet</h2>
            <p>A question-answering chatbot over maintenance history and technical manuals. It remembers the conversation: ask a follow-up like “what fixed them?”.</p>
          </div>
        )}
        {turns.map((t, i) => (
          <div key={i} className="turn">
            <div className="bubble user">{t.question}</div>
            <div className="bubble bot">
              <div className="understood">
                {['city', 'vehicle', 'fault'].map((k) => t.res.understood[k] && <span key={k} className={t.res.understood.inherited.includes(k) ? 'chip inherited' : 'chip'}>{k}: {t.res.understood[k]}{t.res.understood.inherited.includes(k) ? ' (remembered)' : ''}</span>)}
                <span className="chip">intent: {t.res.understood.intent}</span>
              </div>
              {t.res.answer.split('\n').map((l, j) => <p key={j}>{l}</p>)}
              {t.res.summary.length > 0 && <div className="summary"><Mod m={4}>TextRank summary</Mod><ul>{t.res.summary.map((s) => <li key={s}>{s}</li>)}</ul></div>}
              {t.res.evidence.length > 0 && <details><summary>{t.res.evidence.length} source records</summary>
                <ul className="evidence">{t.res.evidence.map((e) => <li key={e.id}><button onClick={() => openRecord(e)}><Plate id={e.vehicleId} /> {e.text} <span className="muted small">{e.date} · {e.source}</span></button></li>)}</ul>
              </details>}
              {t.res.manuals.map((m) => <div key={m.id} className="manual">📘 <b>{m.title}</b> <span className="muted small">{m.id}</span><p>{m.text}</p></div>)}
            </div>
          </div>
        ))}
        {loading && <Loading label="Retrieving and composing an answer…" />}
        <ErrorBox error={error} />
        <div ref={endRef} />
      </div>
      <aside className="chat-side">
        <Panel title="Conversation memory" tag={<Mod m={5}>chatbot</Mod>}>
          {context ? (
            <>
              <p className="small">Follow-up questions inherit:</p>
              <ul className="memory">{['city', 'vehicle', 'fault'].map((k) => <li key={k}><span>{k}</span><b>{context[k] || '-'}</b></li>)}</ul>
              <button className="ghost" onClick={() => setTurns([])}>Start a new conversation</button>
            </>
          ) : <p className="muted small">Empty. Ask a question to start.</p>}
        </Panel>
        <Panel title="Try asking">
          <div className="samples">{STARTERS.map((s) => <button key={s} onClick={() => send(s)}>{s}</button>)}</div>
        </Panel>
      </aside>
      <div className="composer">
        <input value={q} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && send()} placeholder="Ask about vehicles, faults, cities or procedures…" aria-label="Question" maxLength={300} />
        <button className="primary" onClick={() => send()} disabled={loading || !q.trim()}>Ask</button>
      </div>
    </div>
  );
}
