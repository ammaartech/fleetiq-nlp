import React, { useState } from 'react';
import { api } from '../api.js';
import { ErrorBox, Loading, Panel, Plate, Segmented, Sev, SEVERITY_ORDER, useAsync } from '../components/ui.jsx';

export default function Records({ initial, openRecord }) {
  const stats = useAsync(api.stats, []);
  const [filters, setFilters] = useState({ severity: initial?.severity || '', city: '', category: '' });
  const records = useAsync(() => api.records(filters), [filters.severity, filters.city, filters.category]);
  const meta = stats.data?.meta;
  const set = (k, v) => setFilters((f) => ({ ...f, [k]: v }));
  return (
    <div className="page">
      <Panel title={`Triage queue${records.data ? ` · ${records.data.count} records, most urgent first` : ''}`}
        actions={<div className="row wrap">
          <Segmented label="Severity" value={filters.severity} onChange={(v) => set('severity', v)} options={[['', 'All'], ...SEVERITY_ORDER.map((s) => [s, s])]} />
          {meta && [['city', meta.cities, 'All cities'], ['category', meta.categories, 'All categories']].map(([k, opts, all]) => (
            <select key={k} value={filters[k]} aria-label={k} onChange={(e) => set(k, e.target.value)}><option value="">{all}</option>{opts.map((o) => <option key={o}>{o}</option>)}</select>
          ))}
        </div>}>
        <ErrorBox error={records.error} />
        {records.loading && <Loading />}
        {records.data && (
          <table className="table">
            <thead><tr><th>Severity</th><th>Date</th><th>Source</th><th>Record</th><th>Vehicle</th><th>City</th><th>Standard fault</th></tr></thead>
            <tbody>{records.data.records.map((r) => (
              <tr key={r.id} className="clickable" onClick={() => openRecord(r)}>
                <td><Sev s={r.severity} /></td><td className="nowrap">{r.date}</td><td className="small">{r.source}</td>
                <td>{r.text}</td><td><Plate id={r.vehicleId} /></td><td>{r.city}</td><td>{r.faultName}</td>
              </tr>))}
            </tbody>
          </table>
        )}
      </Panel>
    </div>
  );
}
