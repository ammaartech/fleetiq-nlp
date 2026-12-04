import { ask } from '../lib/nlp.js';
import { body, send } from './_util.js';
export default function handler(req, res) {
  const q = req.method === 'POST' ? body(req).question : req.query.question;
  if (!q) return send(res, { error: 'question is required' }, 400);
  send(res, ask(q));
}
