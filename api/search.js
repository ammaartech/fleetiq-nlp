import { search } from '../lib/nlp.js';
import { body, send } from './_util.js';
export default function handler(req, res) {
  const p = req.method === 'POST' ? body(req) : req.query;
  send(res, search(p.q || '', { limit: Number(p.limit) || 15, city: p.city || undefined, source: p.source || undefined, category: p.category || undefined }));
}
