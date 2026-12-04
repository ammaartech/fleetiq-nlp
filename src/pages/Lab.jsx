import React, { useEffect, useState } from 'react';
import { api } from '../api.js';
import { BarList, Heatmap, Scatter } from '../components/charts.jsx';
import { ErrorBox, Loading, Mod, Panel, Segmented, useAsync } from '../components/ui.jsx';

const TABS = [
  ['evaluation', 'Model evaluation', 3], ['attention', 'Attention maps', 5], ['positional', 'Positional encoding', 5],
  ['temperature', 'Temperature sampling', 5], ['vectors', 'Word vectors', 3], ['embeddings', 'Embedding space', 3],
  ['summarize', 'Summariser', 4], ['fsa', 'Finite-state automaton', 1],
];

export default function Lab({ initial }) {
  const [tab, setTab] = useState(initial?.tab || 'evaluation');
  useEffect(() => { if (initial?.tab) setTab(initial.tab); }, [initial?.tab]);
  return (
    <div className="page">
      <nav className="lab-tabs" aria-label="Lab tools">
        {TABS.map(([k, label, m]) => <button key={k} className={tab === k ? 'on' : ''} onClick={() => setTab(k)}>{label} <Mod m={m} /></button>)}
      </nav>
      {tab === 'evaluation' && <Evaluation />}
      {tab === 'attention' && <Attention />}
      {tab === 'positional' && <Positional />}
      {tab === 'temperature' && <Temperature />}
      {tab === 'vectors' && <Vectors />}
      {tab === 'embeddings' && <Embeddings />}
      {tab === 'summarize' && <Summarizer />}
      {tab === 'fsa' && <Fsa />}
    </div>
  );
}

function Evaluation() {
  const { data, error } = useAsync(() => api.lab('evaluation'), []);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading label="Evaluating models on held-out phrasings…" />;
  const c = data.classification;
  const misses = c.items.filter((i) => i.bert !== i.gold || i.rules !== i.gold);
  return (
    <div className="grid">
      <Panel title={`Fault classification · trained on ${c.trainSize} records, tested on ${c.testSize} unseen phrasings`} tag={<Mod m={3}>classification</Mod>} span={6}>
        <BarList data={c.scores.map((s) => [s.name, s.accuracy])} max={1} format={(v) => `${(v * 100).toFixed(1)}%`} />
        <table className="table small"><thead><tr><th>Model</th><th>Accuracy</th><th>Macro-F1</th></tr></thead>
          <tbody>{c.scores.map((s) => <tr key={s.model} className={s.model === c.best ? 'agree' : ''}><td>{s.name}</td><td className="num">{(s.accuracy * 100).toFixed(1)}%</td><td className="num">{s.macroF1.toFixed(3)}</td></tr>)}</tbody></table>
      </Panel>
      <Panel title={`Confusion matrix · ${c.confusion.model}`} span={6}>
        <Heatmap rows={c.confusion.labels} cols={c.confusion.labels.map((l) => l.split(' ')[0])} values={c.confusion.matrix} cell={26} rowLabelWidth={150} />
        <p className="muted small">Rows: true fault. Columns: predicted fault. Numbers on the diagonal are correct.</p>
      </Panel>
      <Panel title="Retrieval models" tag={<Mod m={4}>IR</Mod>} span={4}>
        <table className="table small"><thead><tr><th>Model</th><th>Precision@5</th><th>MRR</th></tr></thead>
          <tbody>{data.retrieval.scores.map((r) => <tr key={r.model}><td>{r.model}</td><td className="num">{r.precisionAt5.toFixed(3)}</td><td className="num">{r.mrr.toFixed(3)}</td></tr>)}</tbody></table>
      </Panel>
      <Panel title="Good-Turing smoothing (bigram counts)" tag={<Mod m={2}>self-study</Mod>} span={8}>
        <table className="table small"><thead><tr><th>c</th><th>N(c) raw</th><th>N(c) smoothed</th><th>c* raw Good-Turing</th><th>c* Simple Good-Turing</th></tr></thead>
          <tbody>{data.goodTuring.map((r) => <tr key={r.c}><td>{r.c}</td><td className="num">{r.Nc}</td><td className="num">{r.NcSmoothed}</td><td className="num">{r.cStarRaw}</td><td className="num"><b>{r.cStar}</b></td></tr>)}</tbody></table>
        <p className="muted small">Raw Good-Turing jumps around because N(c) is noisy on small data. Simple Good-Turing (Gale &amp; Sampson) fits log N(c) against log c with a straight line, which gives smooth adjusted counts.</p>
      </Panel>
      <Panel title="Where the models disagree" span={12}>
        <table className="table small"><thead><tr><th>Unseen phrasing</th><th>True fault</th><th>Rules</th><th>Naive Bayes</th><th>kNN TF-IDF</th><th>BERT</th></tr></thead>
          <tbody>{misses.map((i) => <tr key={i.text}><td>{i.text}</td><td><b>{i.gold}</b></td>{['rules', 'naiveBayes', 'knnTfidf', 'bert'].map((k) => <td key={k} className={i[k] === i.gold ? 'ok-cell' : 'bad-cell'}>{i[k]}</td>)}</tr>)}</tbody></table>
      </Panel>
    </div>
  );
}

function Attention() {
  const [text, setText] = useState('Coolant is boiling near the radiator');
  const [layer, setLayer] = useState(5);
  const [head, setHead] = useState('avg');
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const run = async (t = text, l = layer, h = head) => {
    setError('');
    try { setRes(await api.lab('attention', { text: t, layer: l, head: h })); } catch (e) { setError(e.message); }
  };
  useEffect(() => { run(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="grid">
      <Panel span={12} title="Self-attention inside MiniLM (6 layers × 12 heads)" tag={<Mod m={5}>attention</Mod>}>
        <div className="row wrap">
          <input className="big-input" value={text} maxLength={300} onChange={(e) => setText(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} aria-label="Sentence" />
          <button className="primary" onClick={() => run()}>Show attention</button>
        </div>
        <div className="row wrap">
          <span className="small muted">Layer</span>
          <Segmented label="Layer" value={layer} onChange={(l) => { setLayer(l); run(text, l, head); }} options={[0, 1, 2, 3, 4, 5].map((l) => [l, `${l + 1}`])} />
          <span className="small muted">Head</span>
          <select value={head} onChange={(e) => { setHead(e.target.value); run(text, layer, e.target.value); }} aria-label="Head">
            <option value="avg">Average of 12 heads</option>{Array.from({ length: 12 }, (_, i) => <option key={i} value={i}>Head {i + 1}</option>)}
          </select>
        </div>
        <ErrorBox error={error} />
        {res && <div className="attention-layout">
          <Heatmap rows={res.tokens} cols={res.tokens} values={res.matrix} format={(v) => v.toFixed(2)} showValues={res.tokens.length <= 14} cell={40} rowLabelWidth={90} />
          <div>
            <p className="small">Each row is a token and shows where it looks: softmax(QKᵀ/√d). Strongest link per word, ignoring [CLS] and [SEP]:</p>
            <ul className="links">{res.links.map((l, i) => <li key={i}><code>{l.from}</code> → <code>{l.to}</code> <span className="muted small">{l.weight}</span></li>)}</ul>
          </div>
        </div>}
      </Panel>
    </div>
  );
}

function Positional() {
  const { data, error } = useAsync(() => api.lab('positional', { positions: 32, dims: 64 }), []);
  const [view, setView] = useState('sinusoidal');
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading />;
  const rows = Array.from({ length: data.positions }, (_, i) => `pos ${i}`);
  const cols = Array.from({ length: data.dims }, (_, i) => (i % 8 === 0 ? `${i}` : ''));
  return (
    <div className="grid">
      <Panel span={8} title="Positional encoding: how a transformer knows word order" tag={<Mod m={5}>GPT · BERT</Mod>}
        actions={<Segmented label="Encoding" value={view} onChange={setView} options={[['sinusoidal', 'Sinusoidal (formula)'], ['learnedBert', 'Learned (MiniLM)']]} />}>
        <Heatmap rows={rows} cols={cols} values={data[view]} mode="div" compact rowLabelWidth={60} format={(v) => v.toFixed(3)} />
        <p className="small muted">Blue is negative, grey is zero, red is positive. Sinusoidal: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(…). Low dimensions oscillate fast, high dimensions slowly, so every position gets a unique pattern.</p>
      </Panel>
      <Panel span={4} title="Similarity of position 0 to the others">
        <BarList data={data.positionSimilarity.slice(0, 16).map((v, i) => [`pos ${i}`, Math.max(v, 0)])} max={1} format={(v) => v.toFixed(2)} />
        <p className="small muted">Nearby positions have similar encodings and the similarity decays with distance, which lets attention reason about relative order.</p>
      </Panel>
    </div>
  );
}

function Temperature() {
  const [prompt, setPrompt] = useState('coolant');
  const [temperature, setTemperature] = useState(1.0);
  const [outputs, setOutputs] = useState([]);
  const [dist, setDist] = useState(null);
  const [error, setError] = useState('');
  const run = async () => {
    setError('');
    try {
      const results = await Promise.all([1, 2, 3].map(() => api.lab('generate', { prompt, temperature, seed: Math.floor(Math.random() * 1e6) })));
      setOutputs(results.map((r) => r.text)); setDist(results[0].distribution);
    } catch (e) { setError(e.message); }
  };
  useEffect(() => { run(); }, [temperature]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="grid">
      <Panel span={7} title="Text generation with a temperature" tag={<Mod m={5}>temperature · n-gram</Mod>}>
        <div className="row wrap">
          <input className="big-input" value={prompt} maxLength={100} onChange={(e) => setPrompt(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} aria-label="Prompt" />
          <button className="primary" onClick={run}>Generate</button>
        </div>
        <label className="slider">Temperature <b>{temperature.toFixed(1)}</b>
          <input type="range" min="0.1" max="3" step="0.1" value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} />
        </label>
        <ErrorBox error={error} />
        <ol className="generations">{outputs.map((o, i) => <li key={i}>{o}</li>)}</ol>
        <p className="small muted">P_T(w) ∝ P(w)^(1/T). Low T always picks the likeliest word (safe and repetitive). High T flattens the distribution (varied and surprising). GPT models use the same parameter.</p>
      </Panel>
      <Panel span={5} title="Next-word distribution at this temperature">
        {dist ? <BarList data={dist.map((d) => [d.word, d.p])} max={1} format={(v) => `${(v * 100).toFixed(1)}%`} /> : <Loading />}
      </Panel>
    </div>
  );
}

function Vectors() {
  const [word, setWord] = useState('battery');
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const run = async (w = word) => { setError(''); try { setRes(await api.lab('neighbours', { word: w })); } catch (e) { setError(e.message); } };
  useEffect(() => { run(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  const col = (title, rows, note) => (
    <Panel span={3} title={title}>{rows?.length ? <BarList data={rows.map((r) => [r.word, r.similarity ?? r.ppmi])} max={rows[0].similarity ? 1 : undefined} format={(v) => v.toFixed(2)} /> : <p className="muted small">Word not in this vocabulary.</p>}<p className="small muted">{note}</p></Panel>
  );
  return (
    <div className="grid">
      <Panel span={12} title="Words and vectors: cosine similarity in semantic space" tag={<Mod m={3}>PPMI · LSA · BERT</Mod>}>
        <div className="row">
          <input className="big-input" value={word} maxLength={40} onChange={(e) => setWord(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} aria-label="Word" />
          <button className="primary" onClick={() => run()}>Find similar words</button>
        </div>
        <div className="samples inline">{['battery', 'brake', 'overheating', 'coolant', 'tyre', 'fuel', 'clutch'].map((w) => <button key={w} onClick={() => { setWord(w); run(w); }}>{w}</button>)}</div>
        <ErrorBox error={error} />
      </Panel>
      {res && <>
        {col('BERT word embeddings', res.bert, 'Contextual transformer vectors: closest in meaning.')}
        {col('PPMI vectors', res.ppmi, 'Explicit count vectors (±4-word window). Words used in the same contexts.')}
        {col('SVD / LSA (20 dims)', res.svd, 'PPMI compressed to dense vectors, the counting version of word2vec.')}
        {col('Top PPMI contexts', res.contexts, 'Words that co-occur with it more often than chance.')}
      </>}
    </div>
  );
}

function Embeddings() {
  const { data, error } = useAsync(() => api.lab('embeddings'), []);
  if (error) return <ErrorBox error={error} />;
  if (!data) return <Loading label="Embedding fleet vocabulary with BERT…" />;
  return (
    <Panel title="Visualising embeddings: 384-dimensional BERT vectors projected to 2-D (PCA)" tag={<Mod m={3}>visualising embeddings</Mod>}>
      <Scatter points={data.points} />
      <p className="small muted">Terms with related meanings cluster together without being told the categories. The two axes keep {Math.round(data.explainedVariance * 100)}% of the variance, so some structure lives in other dimensions.</p>
    </Panel>
  );
}

const LONG_REPORT = `The truck left Chennai at 6 am carrying pharmaceutical cargo for a hospital in Bengaluru. Near Vellore the driver noticed the temperature gauge rising steadily. Within ten minutes steam started coming from the bonnet and the engine was clearly overheating. He stopped the vehicle on the shoulder and called the control room. The control room dispatched the nearest service partner from Krishnagiri. A technician found a cracked radiator hose and a coolant level far below the minimum mark. The hose was replaced and the coolant was topped up on site. The cold-chain boxes were checked and remained within the allowed temperature range. The delivery reached the customer three hours late. The vehicle has been scheduled for a full cooling-system inspection.`;

function Summarizer() {
  const [text, setText] = useState(LONG_REPORT);
  const [n, setN] = useState(3);
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const run = async () => { setError(''); try { setRes(await api.lab('summarize', { text, sentences: n })); } catch (e) { setError(e.message); } };
  useEffect(() => { run(); }, [n]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="grid">
      <Panel span={6} title="Long incident report" tag={<Mod m={4}>TextRank</Mod>}>
        <textarea rows={12} value={text} maxLength={6000} onChange={(e) => setText(e.target.value)} aria-label="Report text" />
        <div className="row"><span className="small muted">Sentences in summary</span><Segmented label="Summary length" value={n} onChange={setN} options={[1, 2, 3, 4, 5].map((x) => [x, String(x)])} /><button className="primary" onClick={run}>Summarise</button></div>
        <ErrorBox error={error} />
      </Panel>
      <Panel span={6} title={res ? `Summary · ${res.compression}` : 'Summary'}>
        {res && <>
          <ol className="summary-list">{res.summary.map((s) => <li key={s}>{s}</li>)}</ol>
          <p className="small muted">Every sentence is embedded with BERT, the sentences form a similarity graph, and PageRank scores how central each one is:</p>
          <BarList data={res.sentences.map((s, i) => [`${i + 1}. ${s.slice(0, 48)}…`, res.scores[i]])} format={(v) => v.toFixed(3)} />
        </>}
      </Panel>
    </div>
  );
}

function Fsa() {
  const [plate, setPlate] = useState('KA-01-AB-1234');
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const run = async (p = plate) => { setError(''); try { setRes(await api.lab('fsa', { plate: p })); } catch (e) { setError(e.message); } };
  useEffect(() => { run(); }, []); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <Panel title="Finite-state automaton for Indian registration numbers" tag={<Mod m={1}>regular expressions · FSA</Mod>}>
      <div className="row">
        <input className="big-input mono" value={plate} maxLength={20} onChange={(e) => setPlate(e.target.value)} onKeyDown={(e) => e.key === 'Enter' && run()} aria-label="Registration number" />
        <button className="primary" onClick={() => run()}>Run automaton</button>
      </div>
      <div className="samples inline">{['KA-01-AB-1234', 'TN09AB1234', 'MH 12 Z 4521', 'XX-01-AB-1234', 'KA-01-AB-123', 'KA-0A-AB-1234'].map((p) => <button key={p} onClick={() => { setPlate(p); run(p); }}>{p}</button>)}</div>
      <ErrorBox error={error} />
      {res && <div className={`fsa big ${res.accepted ? 'ok' : 'bad'}`}>
        <b>{res.accepted ? '✓ ACCEPTED' : '✗ REJECTED'}</b> <span>{res.reason}</span>
        <div className="fsa-trace">{res.trace.map((s, i) => <span key={i} className={i === res.trace.length - 1 ? 'last' : ''}>{s}</span>)}</div>
      </div>}
      <p className="small muted">States: S = state letters, D = district digits, L = series letters, N = number digits, _sep = an optional separator. Only N4 accepts, and the state code must be real (KA, TN, MH, DL…).</p>
    </Panel>
  );
}
