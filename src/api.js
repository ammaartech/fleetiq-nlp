// Thin client for the Python API (/api/*). All NLP logic runs on the server.
// Locally, Vite proxies /api to dev_server.py (see vite.config.js); on Vercel the
// same paths are served by the Python functions in /api.

async function request(path, body) {
  let response;
  try {
    response = await fetch(path, body === undefined ? undefined : {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error('Cannot reach the FleetIQ API. Is the server running?');
  }
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(data?.error || `Request failed (${response.status})`);
  return data;
}

const query = (params) => {
  const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v));
  return q.toString() ? `?${q}` : '';
};

export const api = {
  analyze: (text) => request('/api/analyze', { text }),
  analyzeBatch: (texts) => request('/api/analyze', { texts }),
  search: (q, options = {}) => request('/api/search', { q, ...options }),
  ask: (question, context) => request('/api/ask', { question, context }),
  stats: () => request('/api/stats'),
  records: (filters = {}) => request(`/api/records${query(filters)}`),
  lab: (tool, params = {}) => request('/api/lab', { tool, ...params }),
};
