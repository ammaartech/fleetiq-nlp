import React from 'react';
import { SEVERITY, SEVERITY_ORDER, useTip } from './ui.jsx';

// Sequential blue ramp (light -> dark) and a diverging blue/grey/red scale.
const SEQ = ['#eef4fd', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
export function seqColor(t) {
  const i = Math.max(0, Math.min(SEQ.length - 1, Math.round(t * (SEQ.length - 1))));
  return SEQ[i];
}
const inkFor = (t) => (t > 0.55 ? '#fff' : '#1b2433');
function divColor(v) { // v in [-1, 1]
  const a = Math.min(1, Math.abs(v));
  const [r, g, b] = v >= 0 ? [220, 60, 61] : [37, 125, 224];
  const mix = (c) => Math.round(239 + (c - 239) * a);
  return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
}

// Horizontal bar list with direct value labels.
export function BarList({ data, color = 'var(--series-1)', max, format = (v) => v, onSelect }) {
  const tip = useTip();
  const rows = Array.isArray(data) ? data : Object.entries(data).sort((a, b) => b[1] - a[1]);
  const top = max ?? Math.max(...rows.map((r) => r[1]), 1);
  return (
    <div className="barlist">
      {rows.map(([label, value]) => (
        <button key={label} className="bar-row" onClick={onSelect ? () => onSelect(label) : undefined} disabled={!onSelect}
          {...tip(<><b>{label}</b><br />{format(value)}</>)}>
          <span className="bar-label">{label}</span>
          <span className="bar-track"><span className="bar-fill" style={{ width: `${(value / top) * 100}%`, background: SEVERITY[label] ? `var(--st-${SEVERITY[label].cls})` : color }} /></span>
          <span className="bar-value">{format(value)}</span>
        </button>
      ))}
    </div>
  );
}

// Weekly volume: stacked columns by severity, with legend.
export function StackedColumns({ weeks }) {
  const tip = useTip();
  const max = Math.max(...weeks.map((w) => w.total), 1);
  const levels = SEVERITY_ORDER.filter((s) => weeks.some((w) => w[s]));
  return (
    <div className="columns-wrap">
      <div className="legend">{levels.map((s) => <span key={s}><i style={{ background: `var(--st-${SEVERITY[s].cls})` }} />{s}</span>)}</div>
      <div className="columns">
        {weeks.map((w) => (
          <div key={w.week} className="col" {...tip(<><b>Week of {w.week}</b>{levels.map((s) => <div key={s}>{s}: {w[s]}</div>)}<div>Total: {w.total}</div></>)}>
            <span className="col-total">{w.total}</span>
            <div className="col-stack" style={{ height: `${(w.total / max) * 100}%` }}>
              {levels.slice().reverse().map((s) => w[s] ? <span key={s} style={{ flex: w[s], background: `var(--st-${SEVERITY[s].cls})` }} /> : null)}
            </div>
            <span className="col-label">{w.week.slice(5)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

// Single 100% bar for a share breakdown (severity mix).
export function ShareBar({ data }) {
  const tip = useTip();
  const total = Object.values(data).reduce((a, b) => a + b, 0) || 1;
  const rows = SEVERITY_ORDER.filter((s) => data[s]);
  return (
    <div>
      <div className="sharebar">{rows.map((s) => <span key={s} style={{ flex: data[s], background: `var(--st-${SEVERITY[s].cls})` }} {...tip(`${s}: ${data[s]} (${Math.round((data[s] / total) * 100)}%)`)} />)}</div>
      <div className="share-legend">{rows.map((s) => <span key={s}><i style={{ background: `var(--st-${SEVERITY[s].cls})` }} />{SEVERITY[s].icon} {s} <b>{data[s]}</b> <em>{Math.round((data[s] / total) * 100)}%</em></span>)}</div>
    </div>
  );
}

// Heatmap with direct labels in cells. mode: 'seq' (0..max) | 'div' (-1..1)
export function Heatmap({ rows, cols, values, mode = 'seq', showValues = true, cell = 34, format = (v) => v, rowLabelWidth = 120, compact }) {
  const tip = useTip();
  const flat = values.flat();
  const max = Math.max(...flat.map((v) => Math.abs(v)), 1e-9);
  return (
    <div className="heatmap-scroll">
      <table className={`heatmap ${compact ? 'compact' : ''}`}>
        <thead><tr><th style={{ width: rowLabelWidth }} />{cols.map((c, j) => <th key={j} className="hm-col"><span>{c}</span></th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i}>
              <th className="hm-row" style={{ width: rowLabelWidth }}>{r}</th>
              {cols.map((c, j) => {
                const v = values[i][j];
                const t = mode === 'seq' ? v / max : v;
                const bg = mode === 'seq' ? seqColor(t) : divColor(v);
                return (
                  <td key={j} style={{ background: bg, color: mode === 'seq' ? inkFor(t) : '#1b2433', minWidth: cell, height: compact ? 14 : cell }}
                    {...tip(<><b>{r}</b> → <b>{c}</b><br />{format(v)}</>)}>
                    {showValues && !compact ? format(v) : ''}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// 2-D scatter for the embedding map. Categorical colours in fixed order.
const CAT = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'];
export function Scatter({ points }) {
  const tip = useTip();
  const groups = [...new Set(points.map((p) => p.group))];
  const xs = points.map((p) => p.x), ys = points.map((p) => p.y);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const W = 760, H = 420, pad = 40;
  const sx = (x) => pad + ((x - x0) / (x1 - x0 || 1)) * (W - 2 * pad);
  const sy = (y) => H - pad - ((y - y0) / (y1 - y0 || 1)) * (H - 2 * pad);
  const labels = placeLabels(points.map((p) => ({ x: sx(p.x), y: sy(p.y), text: p.term })), W, H);
  return (
    <div>
      <div className="legend">{groups.map((g, i) => <span key={g}><i style={{ background: CAT[i % CAT.length] }} />{g}</span>)}</div>
      <svg viewBox={`0 0 ${W} ${H}`} className="scatter" role="img" aria-label="2-D map of BERT embeddings">
        <line x1={pad} x2={W - pad} y1={H - pad} y2={H - pad} className="axis" />
        <line x1={pad} x2={pad} y1={pad} y2={H - pad} className="axis" />
        <text x={W - pad} y={H - 12} className="axis-label" textAnchor="end">principal component 1</text>
        <text x={12} y={pad - 12} className="axis-label">principal component 2</text>
        {points.map((p, i) => {
          const color = CAT[groups.indexOf(p.group) % CAT.length];
          const l = labels[i];
          return (
            <g key={p.term} {...tip(<><b>{p.term}</b><br />{p.group}</>)}>
              <circle cx={sx(p.x)} cy={sy(p.y)} r={6} fill={color} stroke="var(--surface)" strokeWidth={2} />
              {l && <text x={l.x} y={l.y} textAnchor={l.anchor} className="pt-label">{p.term}</text>}
            </g>
          );
        })}
      </svg>
    </div>
  );
}

// Greedy label placement: try right, left, above, below; skip a label that cannot fit (the tooltip still names it).
function placeLabels(pts, W, H) {
  const CHAR = 6.4, LH = 13, boxes = pts.map((p) => ({ x0: p.x - 7, x1: p.x + 7, y0: p.y - 7, y1: p.y + 7 }));
  const overlaps = (b) => boxes.some((o) => b.x0 < o.x1 && b.x1 > o.x0 && b.y0 < o.y1 && b.y1 > o.y0);
  return pts.map((p) => {
    const w = p.text.length * CHAR;
    const options = [
      { x: p.x + 9, y: p.y + 4, anchor: 'start', b: { x0: p.x + 9, x1: p.x + 9 + w, y0: p.y - 7, y1: p.y + 6 } },
      { x: p.x - 9, y: p.y + 4, anchor: 'end', b: { x0: p.x - 9 - w, x1: p.x - 9, y0: p.y - 7, y1: p.y + 6 } },
      { x: p.x, y: p.y - 10, anchor: 'middle', b: { x0: p.x - w / 2, x1: p.x + w / 2, y0: p.y - 10 - LH + 3, y1: p.y - 7 } },
      { x: p.x, y: p.y + 19, anchor: 'middle', b: { x0: p.x - w / 2, x1: p.x + w / 2, y0: p.y + 8, y1: p.y + 8 + LH } },
    ];
    const fits = options.find((o) => o.b.x0 >= 2 && o.b.x1 <= W - 2 && o.b.y0 >= 0 && o.b.y1 <= H && !overlaps(o.b));
    if (!fits) return null;
    boxes.push(fits.b);
    return fits;
  });
}

// Dependency arcs drawn above the sentence.
export function DependencyArcs({ arcs }) {
  const gap = 92, W = Math.max(arcs.length * gap + 20, 300);
  const xs = arcs.map((_, i) => 20 + i * gap + gap / 2);
  const maxDist = Math.max(1, ...arcs.filter((a) => a.head >= 0).map((a) => Math.abs(a.head - a.id)));
  const H = 40 + Math.min(maxDist, 7) * 22 + 50;
  const base = H - 46;
  return (
    <div className="dep-scroll">
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="dep" role="img" aria-label="Dependency tree">
        <defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="var(--ink-2)" /></marker></defs>
        {arcs.map((a) => {
          if (a.head < 0) return <g key={a.id}><line x1={xs[a.id]} x2={xs[a.id]} y1={14} y2={base - 16} className="dep-root" /><text x={xs[a.id]} y={11} textAnchor="middle" className="dep-label root">ROOT</text></g>;
          const x1 = xs[a.head], x2 = xs[a.id];
          const h = 18 + Math.min(Math.abs(a.head - a.id), 7) * 22;
          const mid = (x1 + x2) / 2;
          return (
            <g key={a.id}>
              <path d={`M${x1},${base - 16} C${x1},${base - 16 - h} ${x2},${base - 16 - h} ${x2},${base - 18}`} className="dep-arc" markerEnd="url(#arrow)" />
              <text x={mid} y={base - 16 - h * 0.78} textAnchor="middle" className="dep-label">{a.relation}</text>
            </g>
          );
        })}
        {arcs.map((a) => (
          <g key={`w${a.id}`}>
            <text x={xs[a.id]} y={base} textAnchor="middle" className="dep-word">{a.word}</text>
            <text x={xs[a.id]} y={base + 18} textAnchor="middle" className="dep-tag">{a.tag}</text>
          </g>
        ))}
      </svg>
    </div>
  );
}

// Constituency tree (CKY) drawn top-down.
export function ParseTree({ tree }) {
  if (!tree) return null;
  let leafX = 0;
  const nodes = [], edges = [];
  const colW = 86, rowH = 46;
  function layout(node, depth) {
    let x;
    if (node.word !== undefined) {
      x = leafX * colW + colW / 2; leafX += 1;
      nodes.push({ x, y: depth * rowH + 20, label: node.label, word: node.word });
      return x;
    }
    const childXs = node.children.map((c) => layout(c, depth + 1));
    x = (Math.min(...childXs) + Math.max(...childXs)) / 2;
    nodes.push({ x, y: depth * rowH + 20, label: node.label });
    childXs.forEach((cx, i) => edges.push({ x1: x, y1: depth * rowH + 26, x2: cx, depth: depth + 1, child: node.children[i] }));
    return x;
  }
  layout(tree, 0);
  const maxDepth = Math.max(...nodes.map((n) => n.y));
  const W = leafX * colW, H = maxDepth + 50;
  return (
    <div className="dep-scroll">
      <svg viewBox={`0 0 ${W} ${H}`} width={W} height={H} className="tree" role="img" aria-label="Constituency parse tree">
        {edges.map((e, i) => <line key={i} x1={e.x1} y1={e.y1} x2={e.x2} y2={e.depth * rowH + 8} className="tree-edge" />)}
        {nodes.map((n, i) => (
          <g key={i}>
            <text x={n.x} y={n.y} textAnchor="middle" className={n.word !== undefined ? 'tree-pos' : 'tree-nt'}>{n.label}</text>
            {n.word !== undefined && <text x={n.x} y={n.y + 18} textAnchor="middle" className="tree-word">{n.word}</text>}
          </g>
        ))}
      </svg>
    </div>
  );
}
