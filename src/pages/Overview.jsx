import React from 'react';
import { api } from '../api.js';
import { BarList, Heatmap, ShareBar, StackedColumns } from '../components/charts.jsx';
import { ErrorBox, Loading, Mod, Panel, Plate, Sev, useAsync } from '../components/ui.jsx';

export default function Overview({ openRecord, go }) {
  const stats = useAsync(api.stats, []);
  const evaluation = useAsync(() => api.lab('evaluation'), []);
  if (stats.error) return <ErrorBox error={stats.error} />;
  if (!stats.data) return <Loading label="Loading fleet intelligence…" />;
  const s = stats.data;
  const critical = s.bySeverity.Critical || 0, high = s.bySeverity.High || 0;
  const bert = evaluation.data?.classification.scores.find((x) => x.model === 'bert');
  const cities = s.meta.cities;
  const cats = s.meta.categories.filter((c) => cities.some((city) => s.cityCategory[city]?.[c]));

  return (
    <div className="page">
      <div className="kpis">
        <Kpi value={s.total} label="Text records analysed" note={`${s.dateRange[0]} → ${s.dateRange[1]}`} />
        <Kpi value={critical} label="Critical" tone="critical" note="Stop vehicle immediately" onClick={() => go('records', { severity: 'Critical' })} />
        <Kpi value={high} label="High" tone="serious" note="Same-day inspection" onClick={() => go('records', { severity: 'High' })} />
        <Kpi value={s.duplicateGroups} label="Repeat-failure groups" note={`${s.recordsInDuplicates} records merged`} />
        <Kpi value={bert ? `${(bert.accuracy * 100).toFixed(1)}%` : '…'} label="BERT classifier accuracy" note="on 44 unseen phrasings" onClick={() => go('lab', { tab: 'evaluation' })} />
      </div>

      <div className="grid">
        <Panel title="Weekly incident volume by severity" span={7}>
          <StackedColumns weeks={s.weekly} />
        </Panel>

        <Panel title="Severity mix" span={5}>
          <ShareBar data={s.bySeverity} />
          <h4 className="subhead">Records by source</h4>
          <BarList data={s.bySource} />
        </Panel>

        <Panel title="Needs attention now" tag={<Mod m={1}>triage</Mod>} span={5} actions={<button className="link" onClick={() => go('records')}>All records →</button>}>
          <ul className="queue">
            {s.triage.map((r) => (
              <li key={r.id}><button onClick={() => openRecord(r)}>
                <Sev s={r.severity} />
                <span className="q-text">{r.text}</span>
                <span className="q-meta"><Plate id={r.vehicleId} /> {r.city} · {r.date}</span>
              </button></li>
            ))}
          </ul>
        </Panel>

        <Panel title="Faults by category and city" span={7}>
          <Heatmap rows={cats} cols={cities} values={cats.map((c) => cities.map((city) => s.cityCategory[city]?.[c] || 0))} rowLabelWidth={130} cell={58} />
          <p className="muted small">Darker cells mean more records. Hover for exact counts.</p>
        </Panel>

        <Panel title="Repeat failures: same vehicle, same fault, different wording" tag={<Mod m={3}>normalisation</Mod>} span={7}>
          <table className="table">
            <thead><tr><th>Vehicle</th><th>Fault</th><th>Reports</th><th>Last seen</th><th>Sample wording</th></tr></thead>
            <tbody>{s.repeatGroups.slice(0, 7).map((g) => (
              <tr key={g.vehicleId + g.fault} className="clickable" onClick={() => openRecord(g.records[g.records.length - 1])}>
                <td><Plate id={g.vehicleId} /><div className="muted small">{g.city}</div></td>
                <td><b>{g.fault}</b></td><td className="num">{g.count}</td><td>{g.lastSeen}</td>
                <td className="small">{[...new Set(g.records.map((r) => r.text))].slice(0, 2).map((t) => <div key={t}>“{t}”</div>)}</td>
              </tr>))}
            </tbody>
          </table>
        </Panel>

        <Panel title="Standard fault names" span={5}><BarList data={s.byFault} /></Panel>

        <Panel title="Topics discovered without labels (NMF)" tag={<Mod m={4}>topic modelling</Mod>} span={12}>
          <div className="topics">
            {s.topics.topics.map((t) => (
              <div key={t.topic} className="topic">
                <div className="topic-head"><b>Topic {t.topic}</b><span>{t.size} records</span></div>
                <div className="topic-words">{t.words.map((w) => <span key={w}>{w}</span>)}</div>
                <div className="muted small">Mostly <b>{t.label}</b> ({Math.round(t.purity * 100)}%)</div>
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}

function Kpi({ value, label, note, tone, onClick }) {
  const Tag = onClick ? 'button' : 'div';
  return (
    <Tag className={`kpi ${tone ? `kpi-${tone}` : ''}`} onClick={onClick}>
      <span className="kpi-label">{label}</span>
      <b className="kpi-value">{value}</b>
      <span className="kpi-note">{note}</span>
    </Tag>
  );
}
