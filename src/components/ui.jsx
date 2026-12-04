import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';

// ---------- Severity: status colour + icon + label (never colour alone) ----------
export const SEVERITY = {
  Critical: { icon: '▲', cls: 'critical' },
  High: { icon: '◆', cls: 'serious' },
  Medium: { icon: '●', cls: 'warning' },
  Low: { icon: '▼', cls: 'good' },
  Info: { icon: '○', cls: 'info' },
};
export const SEVERITY_ORDER = ['Critical', 'High', 'Medium', 'Low', 'Info'];

export function Sev({ s }) {
  const meta = SEVERITY[s] || SEVERITY.Info;
  return <span className={`sev sev-${meta.cls}`}><i aria-hidden>{meta.icon}</i>{s}</span>;
}

// Indian registration plate chip
export function Plate({ id }) {
  if (!id) return <span className="muted">-</span>;
  return <span className="plate"><b aria-hidden>IND</b>{id}</span>;
}

// Syllabus module tag, e.g. <Mod m={3}>BERT</Mod>
export const Mod = ({ m, children }) => <span className={`mod mod-${m}`}>M{m}{children ? <> · {children}</> : null}</span>;

export function Panel({ title, tag, actions, children, className = '', span }) {
  return (
    <section className={`panel ${className}`} style={span ? { gridColumn: `span ${span}` } : undefined}>
      {(title || tag || actions) && (
        <header className="panel-head">
          <h3>{title}</h3>
          <div className="panel-tools">{tag}{actions}</div>
        </header>
      )}
      <div className="panel-body">{children}</div>
    </section>
  );
}

export const ErrorBox = ({ error }) => (error ? <div className="error" role="alert">⚠ {error}</div> : null);
export const Loading = ({ label = 'Working…' }) => <div className="loading"><span className="spinner" />{label}</div>;
export const Empty = ({ children }) => <p className="empty">{children}</p>;

// Runs an async call and tracks { data, error, loading }.
export function useAsync(fn, deps = [], immediate = true) {
  const [state, setState] = useState({ data: null, error: '', loading: immediate });
  const run = useCallback(async (...args) => {
    setState((s) => ({ ...s, loading: true, error: '' }));
    try {
      const data = await fn(...args);
      setState({ data, error: '', loading: false });
      return data;
    } catch (e) {
      setState({ data: null, error: e.message, loading: false });
      return null;
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  useEffect(() => { if (immediate) run(); }, [run, immediate]);
  return { ...state, run };
}

export function Segmented({ options, value, onChange, label }) {
  return (
    <div className="segmented" role="radiogroup" aria-label={label}>
      {options.map((o) => {
        const [val, text] = Array.isArray(o) ? o : [o, o];
        return <button key={val} role="radio" aria-checked={value === val} className={value === val ? 'on' : ''} onClick={() => onChange(val)}>{text}</button>;
      })}
    </div>
  );
}

// ---------- Tooltip (one shared floating box) ----------
const TipContext = createContext(() => {});
export function TipProvider({ children }) {
  const [tip, setTip] = useState(null);
  return (
    <TipContext.Provider value={setTip}>
      {children}
      {tip && <div className="tooltip" style={{ left: tip.x + 14, top: tip.y + 14 }}>{tip.content}</div>}
    </TipContext.Provider>
  );
}
export function useTip() {
  const setTip = useContext(TipContext);
  return (content) => ({
    onMouseMove: (e) => setTip({ x: e.clientX, y: e.clientY, content }),
    onMouseLeave: () => setTip(null),
  });
}
