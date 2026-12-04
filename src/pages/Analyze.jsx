import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { DependencyArcs, ParseTree } from '../components/charts.jsx';
import { Empty, ErrorBox, Loading, Mod, Panel, Plate, Sev, Segmented } from '../components/ui.jsx';

const SAMPLES = [
  'Motor is geting heated near Pune, MH12AB4521. It stopped after 50 km.',
  'Radiater hose cracked on KA 01 XY 7788 and coolant is leking.',
  'Brakes are not working properly, the pedal feels spongy. Carrying pharma to Chennai.',
  'The needle on the temperature gauge is in the red zone',
  'Battery voltage is below normal (11.4V) on TS07CD1290 in Hyderabad.',
  'It is very hot outside today, waiting at Mumbai depot.',
  'Vehicle stopped at the toll plaza for documents.',
];

export default function Analyze({ openRecord }) {
  const [text, setText] = useState(SAMPLES[0]);
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const run = async (t = text) => {
    setLoading(true); setError('');
    try { setRes(await api.analyze(t)); } catch (e) { setError(e.message); setRes(null); }
    setLoading(false);
  };
  useEffect(() => { run(SAMPLES[0]); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="page analyze">
      <aside className="analyze-input">
        <Panel title="Message to analyse">
          <textarea rows={6} value={text} onChange={(e) => setText(e.target.value)} maxLength={2000}
            onKeyDown={(e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) run(); }} aria-label="Message text" />
          <button className="primary wide" onClick={() => run()} disabled={loading || !text.trim()}>{loading ? 'Analysing…' : 'Run full NLP pipeline'}</button>
          <p className="muted small">Ctrl/⌘ + Enter to run. Try a typo, a vague word or a pronoun.</p>
          <div className="samples">{SAMPLES.map((s) => <button key={s} onClick={() => { setText(s); run(s); }}>{s}</button>)}</div>
        </Panel>
      </aside>
      <div className="analyze-output">
        <ErrorBox error={error} />
        {loading && !res && <Loading label="Running 14 NLP stages…" />}
        {!res && !loading && <Empty>Pick a sample or type a message. Every syllabus component runs on it, from regular expressions to BERT.</Empty>}
        {res && <AnalysisView res={res} openRecord={openRecord} />}
      </div>
    </div>
  );
}

export function AnalysisView({ res, openRecord, compact }) {
  const [tagger, setTagger] = useState('hybrid');
  const m = res.models;
  return (
    <div className="grid">
      <Panel title="Decision" span={compact ? 12 : 7} className="decision">
        <div className="decision-head">
          <div><div className="eyebrow">{res.category}</div><div className="decision-fault">{res.canonicalFault}</div></div>
          <Sev s={res.severity.label} />
        </div>
        <p className="action">➜ {res.severity.action}</p>
        <p className="small muted">Decided by <b>{res.decidedBy}</b> · {m.agreement}</p>
        {res.spelling.changed && <p className="small">Read as: <i>“{res.correctedText}”</i></p>}
        <table className="table votes">
          <thead><tr><th>Model</th><th>Prediction</th><th>Confidence</th></tr></thead>
          <tbody>{[['rules', 'Rule-based taxonomy', 1], ['naiveBayes', 'Naive Bayes', 3], ['knnTfidf', 'kNN · TF-IDF', 3], ['bert', 'BERT + kNN', 3], ['ensemble', 'Ensemble vote', 3]].map(([k, name, mod]) => (
            <tr key={k} className={m[k].name === res.canonicalFault ? 'agree' : ''}><td>{name} <Mod m={mod} /></td><td>{m[k].name}</td><td className="num">{Math.round(m[k].confidence * 100)}%</td></tr>
          ))}</tbody>
        </table>
      </Panel>

      <Panel title="Why: nearest labelled examples" tag={<Mod m={3}>BERT</Mod>} span={compact ? 12 : 5}>
        {res.nearestExamples.map((n) => (
          <div key={n.text} className="nearest"><span className="sim">{n.similarity.toFixed(2)}</span><div><div>{n.text}</div><div className="muted small">{n.fault}</div></div></div>
        ))}
        {res.evidence.length > 0 && <p className="small">Keyword evidence: {res.evidence.map((e) => <code key={e}>{e}</code>)}</p>}
      </Panel>

      <Panel title="Entities and plate validation" tag={<Mod m={1}>regex · FSA</Mod>} span={compact ? 12 : 6}>
        <Highlight text={res.correctedText} entities={res.entities} />
        {res.plateValidation.map((p) => (
          <div key={p.input} className={`fsa ${p.accepted ? 'ok' : 'bad'}`}>
            <b>{p.accepted ? '✓' : '✗'} {p.input}</b> <span className="muted small">{p.reason}</span>
            <div className="fsa-trace">{p.trace.map((st, i) => <span key={i}>{st}</span>)}</div>
          </div>
        ))}
      </Panel>

      <Panel title="Spelling and morphology" tag={<Mod m={1}>edit distance</Mod>} span={compact ? 12 : 6}>
        {res.spelling.corrections.length ? res.spelling.corrections.map((c) => (
          <div key={c.position} className="correction"><s>{c.original}</s> → <b>{c.corrected}</b> <span className="muted small">{c.distance} edit{c.distance > 1 ? 's' : ''}</span></div>
        )) : <p className="muted small">No spelling errors detected.</p>}
        <div className="morph">{res.morphology.slice(0, 8).map((p) => (
          <div key={p.word}><b>{p.word}</b> = {p.prefix && <span className="affix">{p.prefix.split(' ')[0]}</span>}<span className="root">{p.root}</span>{p.suffix && <span className="affix">{p.suffix}</span>}<span className="muted small"> {p.feature}</span></div>
        ))}</div>
      </Panel>

      {!compact && <Panel title="Part-of-speech tagging" tag={<Mod m={1}>rule · HMM · hybrid</Mod>} span={12}
        actions={<Segmented label="Tagger" value={tagger} onChange={setTagger} options={[['rule', 'Rule-based'], ['hmm', 'HMM (Viterbi)'], ['hybrid', 'Hybrid']]} />}>
        <div className="pos">{res.pos.tokens.map((t, i) => (
          <span key={i} className={`pos-tok ${res.pos.rule[i] !== res.pos.hmm[i] ? 'disagree' : ''}`}><b>{t}</b><em className={`tag tag-${res.pos[tagger][i]}`}>{res.pos[tagger][i]}</em></span>
        ))}</div>
        <p className="small muted">Taggers agree on {Math.round(res.pos.agreement * 100)}% of tokens. Underlined words are where they differ.{res.pos.unknownWords.length > 0 && <> Unknown words (handled by suffix rules): {res.pos.unknownWords.join(', ')}</>}</p>
      </Panel>}

      {!compact && <Panel title="Dependency parse (transition-based, arc-standard)" tag={<Mod m={2}>parsing</Mod>} span={12}>
        {res.parse.sentenceCount > 1 && <p className="small muted">Showing sentence 1 of {res.parse.sentenceCount}: “{res.parse.sentence}”. Facts below come from every sentence.</p>}
        <DependencyArcs arcs={res.parse.dependency.arcs} />
        {res.parse.relations.length > 0 && <div className="relations">Extracted facts: {res.parse.relations.map((r, i) => <span key={i} className="rel"><b>{r.subject}</b> → {r.predicate}</span>)}</div>}
        <details><summary>Show {res.parse.dependency.transitions.length} parser transitions</summary>
          <ol className="transitions">{res.parse.dependency.transitions.map((t, i) => <li key={i}><code>{t.action}</code> stack [{t.stack.join(' ')}] buffer [{t.buffer.join(' ')}]</li>)}</ol>
        </details>
      </Panel>}

      {!compact && <Panel title={`Constituency parse (CKY) ${res.parse.constituency.complete ? '' : '· fragment'}`} tag={<Mod m={2}>CFG</Mod>} span={12}>
        <ParseTree tree={res.parse.constituency.tree} />
        <code className="bracketed">{res.parse.constituency.bracketed}</code>
      </Panel>}

      <Panel title="Word-sense disambiguation" tag={<Mod m={3}>Lesk · BERT</Mod>} span={compact ? 12 : 6}>
        {res.ambiguity.length ? res.ambiguity.map((a) => (
          <div key={a.word} className="wsd">
            <div><code>{a.word}</code> → <b>{a.resolved || 'needs clarification'}</b></div>
            {a.options.length > 0 && <table className="table small"><thead><tr><th>Sense</th><th>Lesk overlap</th><th>BERT similarity</th></tr></thead>
              <tbody>{a.options.map((o) => <tr key={o} className={o === a.resolved ? 'agree' : ''}><td>{o}</td><td className="num">{a.lesk[o]}</td><td className="num">{a.bert[o].toFixed(2)}</td></tr>)}</tbody></table>}
          </div>
        )) : <p className="muted small">No ambiguous words in this message.</p>}
      </Panel>

      <Panel title="Language model and coreference" tag={<Mod m={2}>n-gram</Mod>} span={compact ? 12 : 6}>
        <div className="lm">
          <div><span className="muted small">Perplexity (Laplace)</span><b>{res.languageModel.perplexityLaplace}</b></div>
          <div><span className="muted small">Perplexity (Good-Turing)</span><b>{res.languageModel.perplexityGoodTuring}</b></div>
          <div><span className="muted small">Typical report</span><b>{res.languageModel.typicalPerplexity}</b></div>
        </div>
        <p className="small">{res.languageModel.unusual ? '⚠ Unusual wording: route to a human reader.' : '✓ Reads like a normal fleet report.'} Unknown words: {Math.round(res.languageModel.oovRate * 100)}%. Likely next word: {res.languageModel.nextWords.slice(0, 3).map((w) => <code key={w.word}>{w.word}</code>)}</p>
        <div className="coref"><Mod m={5}>coreference</Mod> {res.coreference.length ? res.coreference.map((c) => <span key={c.position}> “<b>{c.pronoun}</b>” refers to <b>{c.antecedent}</b></span>) : <span className="muted small"> no pronouns to resolve</span>}</div>
      </Panel>

      <Panel title="Similar past incidents" tag={<Mod m={4}>hybrid retrieval</Mod>} span={12}>
        <ul className="similar">{res.similar.map((r) => (
          <li key={r.id}><button onClick={() => openRecord?.(r)}><Sev s={r.severity} /><span>{r.text}</span><span className="muted small">{r.faultName} · {r.city} · {r.date}</span></button></li>
        ))}</ul>
      </Panel>
    </div>
  );
}

function Highlight({ text, entities }) {
  const parts = []; let i = 0;
  for (const e of entities) {
    if (e.start > i) parts.push(text.slice(i, e.start));
    parts.push(<mark key={e.start} className={`ent ent-${e.type}`} title={`${e.type}: ${e.value}`}>{e.type === 'VEHICLE_ID' ? <Plate id={e.value} /> : text.slice(e.start, e.end)}<sub>{e.type.replace('_', ' ')}</sub></mark>);
    i = e.end;
  }
  parts.push(text.slice(i));
  return <p className="highlight">{parts}</p>;
}
