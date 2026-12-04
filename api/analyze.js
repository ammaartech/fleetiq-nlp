import { analyze } from '../lib/nlp.js';
import { body, send } from './_util.js';
export default function handler(req, res) {
  const { text, texts } = body(req);
  if (Array.isArray(texts)) return send(res, { results: texts.filter(Boolean).map(analyze) });
  if (!text) return send(res, { error: 'text is required' }, 400);
  send(res, analyze(text));
}
