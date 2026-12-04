import { stats, META } from '../lib/nlp.js';
import { send } from './_util.js';
export default function handler(req, res) { send(res, { ...stats(), meta: META }); }
