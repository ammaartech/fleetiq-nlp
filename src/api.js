// Calls the Vercel serverless API. If the API is unreachable (e.g. `vite dev` without
// `vercel dev`), the same NLP engine runs in the browser, so the app never breaks.
import * as engine from '../lib/nlp.js';

async function call(path, payload, local) {
  try {
    const r = await fetch(path, payload ? { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) } : undefined);
    if (!r.ok || !(r.headers.get('content-type') || '').includes('json')) throw new Error('no api');
    return { ...(await r.json()), _via: 'server' };
  } catch {
    return { ...local(), _via: 'browser' };
  }
}

export const api = {
  analyze: (text) => call('/api/analyze', { text }, () => engine.analyze(text)),
  analyzeBatch: (texts) => call('/api/analyze', { texts }, () => ({ results: texts.map(engine.analyze) })),
  search: (q, f = {}) => call('/api/search', { q, ...f }, () => engine.search(q, { limit: 15, ...f })),
  ask: (question) => call('/api/ask', { question }, () => engine.ask(question)),
  stats: () => call('/api/stats', null, () => ({ ...engine.stats(), meta: engine.META })),
};
