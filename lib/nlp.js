// FleetIQ NLP engine — pure JavaScript, no external API.
// Normalization -> fault classification -> entity extraction -> ambiguity resolution
// -> severity triage -> TF-IDF semantic search with concept expansion -> extractive QA.
import { RECORDS, MANUALS, CITIES, CARGO } from './data.js';

// ---------- 1. Fault taxonomy (canonical fault, category, severity, synonyms) ----------
export const FAULTS = {
  overheat: { name: 'Engine Overheating', category: 'Cooling System', severity: 3,
    phrases: ['overheat', 'temperature is very high', 'temperature high', 'getting heated', 'running hot', 'becomes hot', 'engine hot', 'red mark', 'coolant is boiling', 'coolant boiling', 'steam', 'temperature exceeds', 'temp reached', 'thermostat', 'radiator fan', 'heating up', 'heated'],
    words: ['overheat', 'overheating', 'heat', 'heated', 'hot', 'temperature', 'temp', 'boil', 'boiling', 'thermostat', 'steam', 'radiator'] },
  coolant_leak: { name: 'Coolant Leakage', category: 'Cooling System', severity: 2,
    phrases: ['coolant leak', 'coolant leakage', 'radiator hose', 'green water', 'dripping under', 'coolant level low', 'hose cracked'],
    words: ['coolant', 'leak', 'leakage', 'dripping', 'hose', 'radiator'] },
  battery: { name: 'Low Battery Voltage', category: 'Electrical', severity: 2,
    phrases: ['battery voltage', 'below normal', 'not starting', 'self is', 'self weak', 'dead battery', 'battery replaced', 'battery weak', 'voltage dropped'],
    words: ['battery', 'voltage', 'volt', 'starting', 'self', 'cranking', 'terminal', 'terminals'] },
  alternator: { name: 'Alternator / Charging Fault', category: 'Electrical', severity: 2,
    phrases: ['alternator', 'not charging', 'battery light', 'charging light', 'belt loose'],
    words: ['alternator', 'charging', 'belt'] },
  brake: { name: 'Brake System Failure', category: 'Brakes', severity: 4,
    phrases: ['brake', 'brakes are not working', 'spongy', 'brake pads', 'air pressure', 'squealing'],
    words: ['brake', 'brakes', 'braking', 'pads', 'spongy', 'squeal', 'squealing', 'pedal'] },
  tyre: { name: 'Tyre Puncture / Burst', category: 'Tyres', severity: 3,
    phrases: ['puncture', 'tyre burst', 'tire burst', 'flat tyre', 'flat tire', 'tyres replaced', 'wheel alignment'],
    words: ['tyre', 'tyres', 'tire', 'tires', 'puncture', 'punctured', 'burst', 'flat', 'wheel'] },
  transmission: { name: 'Clutch / Gearbox Fault', category: 'Transmission', severity: 2,
    phrases: ['gear is slipping', 'gear slipping', 'clutch', 'not engaging', 'gearbox'],
    words: ['gear', 'gearbox', 'clutch', 'slipping', 'engaging', 'transmission'] },
  fuel: { name: 'Fuel System Issue', category: 'Fuel System', severity: 2,
    phrases: ['fuel leak', 'mileage dropped', 'diesel smell', 'injector', 'black smoke', 'fuel level dropped'],
    words: ['fuel', 'diesel', 'petrol', 'injector', 'mileage', 'smoke', 'exhaust'] },
  stall: { name: 'Engine Stall / Breakdown', category: 'Engine', severity: 3,
    phrases: ['stopped suddenly', 'engine died', 'switched off on its own', 'will not start', "won't start", 'broken down', 'breakdown', 'stalled'],
    words: ['stall', 'stalled', 'died', 'breakdown', 'broken', 'stopped'] },
  accident: { name: 'Collision / Accident', category: 'Safety', severity: 4,
    phrases: ['collided', 'collision', 'hit the', 'accident', 'crash', 'rammed', 'bumper damaged', 'injur'],
    words: ['accident', 'collision', 'collided', 'crash', 'hit', 'bumper', 'injury', 'injuries', 'damage', 'damaged'] },
  delay: { name: 'Delivery Delay', category: 'Customer Impact', severity: 2,
    phrases: ['delivery delayed', 'arrived', 'late', 'not delivered', 'shipment', 'consignment', 'delayed'],
    words: ['delay', 'delayed', 'late', 'delivery', 'shipment', 'consignment', 'customer'] },
};
export const SEVERITY = ['Info', 'Low', 'Medium', 'High', 'Critical'];

// ---------- 2. Text normalization ----------
const STOP = new Set('a an the is are was were be been to of in on at for and or but with by from this that it its as near very please again our my we i he she they has have had do does did not no so up down after before while into over about which what who how many any all there their'.split(' '));
export function stem(w) {
  return w.replace(/(ings|ing|edly|ed|es|s|ly)$/, '').replace(/(.)\1$/, '$1') || w;
}
export function tokenize(text) {
  return (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter((t) => !STOP.has(t) && t.length > 1);
}
const STEMMED_WORDS = Object.fromEntries(Object.entries(FAULTS).map(([k, f]) => [k, new Set(f.words.map(stem))]));

// ---------- 3. Classification (multi-label, explainable) ----------
export function classify(text) {
  const low = text.toLowerCase();
  const stems = tokenize(text).map(stem);
  const scores = Object.entries(FAULTS).map(([key, f]) => {
    const evidence = [];
    let score = 0;
    for (const p of f.phrases) if (low.includes(p)) { score += 3; evidence.push(p); }
    for (const s of stems) if (STEMMED_WORDS[key].has(s)) { score += 1; if (!evidence.some((e) => e.includes(s))) evidence.push(s); }
    return { key, name: f.name, category: f.category, score, evidence: [...new Set(evidence)] };
  }).filter((s) => s.score > 0).sort((a, b) => b.score - a.score);
  const total = scores.reduce((t, s) => t + s.score, 0) || 1;
  scores.forEach((s) => (s.confidence = +(s.score / total).toFixed(2)));
  const top = scores[0] || { key: 'unknown', name: 'Unclassified', category: 'General', score: 0, confidence: 0, evidence: [] };
  return { primary: top, secondary: scores.slice(1, 3).filter((s) => s.score >= 2) };
}

// ---------- 4. Named-entity extraction ----------
const CITY_ALIASES = { bengaluru: 'Bengaluru', bangalore: 'Bengaluru', chennai: 'Chennai', madras: 'Chennai', hyderabad: 'Hyderabad', mumbai: 'Mumbai', bombay: 'Mumbai', pune: 'Pune', delhi: 'Delhi', 'new delhi': 'Delhi' };
const COMPONENTS = ['radiator', 'radiator hose', 'radiator fan', 'coolant', 'thermostat', 'water pump', 'engine', 'motor', 'battery', 'alternator', 'belt', 'terminals', 'brake pads', 'brake', 'brake fluid', 'tyre', 'tire', 'wheel', 'clutch plate', 'clutch', 'gearbox', 'gear', 'fuel injector', 'injector', 'fuel', 'exhaust', 'bumper', 'bonnet', 'dashboard', 'temperature indicator'];
const ACTIONS = ['replaced', 'repaired', 'flushed', 'cleaned', 'tensioned', 'topped up', 'inspected', 'changed', 'alignment done'];

export function extractEntities(text) {
  const ents = [];
  const add = (type, re, norm = (m) => m[0]) => {
    for (const m of text.matchAll(re)) ents.push({ type, text: m[0], value: norm(m), start: m.index, end: m.index + m[0].length });
  };
  add('VEHICLE_ID', /\b([A-Z]{2})[-\s]?(\d{1,2})[-\s]?([A-Z]{1,3})[-\s]?(\d{4})\b/gi, (m) => `${m[1]}-${m[2].padStart(2, '0')}-${m[3]}-${m[4]}`.toUpperCase());
  add('TEMPERATURE', /\b(\d{2,3})\s?(°\s?c|deg(?:rees)?\s?c?|celsius)\b/gi, (m) => `${m[1]} °C`);
  add('VOLTAGE', /\b(\d{1,2}(?:\.\d)?)\s?v(?:olts?)?\b/gi, (m) => `${m[1]} V`);
  add('DISTANCE', /\b(\d{1,4})\s?(km|kms|kilomet(?:er|re)s?)\b/gi, (m) => `${m[1]} km`);
  add('DURATION', /\b(\d{1,3})\s?(hours?|hrs?|days?|minutes?|mins?)\b/gi);
  add('DATE', /\b(\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|today|yesterday)\b/gi);
  add('CITY', new RegExp(`\\b(${Object.keys(CITY_ALIASES).join('|')})\\b`, 'gi'), (m) => CITY_ALIASES[m[0].toLowerCase()]);
  add('CARGO', /\b(pharma(?:ceutical)?s?|medicines?|automobile components?|auto parts|raw materials?|consumer goods|e-?commerce|parcels?)\b/gi);
  const sorted = [...COMPONENTS].sort((a, b) => b.length - a.length);
  add('COMPONENT', new RegExp(`\\b(${sorted.join('|')})s?\\b`, 'gi'), (m) => m[1].toLowerCase());
  add('ACTION', new RegExp(`\\b(${ACTIONS.join('|')})\\b`, 'gi'), (m) => m[0].toLowerCase());
  // remove overlaps (keep longest / earliest)
  ents.sort((a, b) => a.start - b.start || b.end - a.end);
  const out = [];
  for (const e of ents) if (!out.length || e.start >= out[out.length - 1].end) out.push(e);
  return out;
}

// ---------- 5. Ambiguity detection + context-based sense resolution ----------
const AMBIGUOUS = {
  hot: { senses: { 'engine temperature (fault)': ['engine', 'motor', 'temperature', 'coolant', 'travelling', 'running', 'bonnet', 'gauge'], 'ambient weather (not a fault)': ['weather', 'outside', 'afternoon', 'summer', 'sun', 'day'], 'cargo temperature / cold-chain': ['cargo', 'pharma', 'medicine', 'container', 'reefer', 'cold'] } },
  heated: { senses: { 'engine temperature (fault)': ['engine', 'motor', 'highway', 'temperature'], 'argument / driver behaviour': ['argument', 'customer', 'driver', 'police'] } },
  stopped: { senses: { 'breakdown (fault)': ['suddenly', 'died', 'engine', 'highway', 'won', 'start'], 'planned / traffic stop': ['signal', 'checkpost', 'toll', 'police', 'traffic', 'rest', 'lunch'] } },
  noise: { senses: { 'brake noise': ['brake', 'braking', 'pedal'], 'engine noise': ['engine', 'motor', 'knocking'], 'suspension noise': ['bump', 'suspension', 'speed breaker', 'pothole'] } },
  leak: { senses: { 'coolant leak': ['coolant', 'radiator', 'green', 'hose'], 'fuel leak': ['fuel', 'diesel', 'petrol', 'smell'], 'oil leak': ['oil', 'black', 'engine oil'] } },
  leakage: { senses: { 'coolant leak': ['coolant', 'radiator', 'green', 'hose'], 'fuel leak': ['fuel', 'diesel'], 'oil leak': ['oil'] } },
  light: { senses: { 'dashboard warning light': ['dashboard', 'warning', 'battery', 'glowing', 'indicator', 'check'], 'headlight / tail-light': ['headlight', 'tail', 'night', 'lamp'] } },
  smoke: { senses: { 'exhaust smoke (fuel/engine)': ['exhaust', 'black', 'white', 'silencer'], 'smoke from bonnet (overheating/fire)': ['bonnet', 'engine bay', 'steam', 'burning'] } },
  problem: { senses: {} }, issue: { senses: {} },
};
export function detectAmbiguity(text) {
  const low = text.toLowerCase();
  const toks = new Set(tokenize(text));
  const out = [];
  for (const [word, { senses }] of Object.entries(AMBIGUOUS)) {
    if (!new RegExp(`\\b${word}\\b`).test(low)) continue;
    let best = null, bestScore = 0;
    for (const [sense, cues] of Object.entries(senses)) {
      const s = cues.filter((c) => (c.includes(' ') ? low.includes(c) : toks.has(c))).length;
      if (s > bestScore) { best = sense; bestScore = s; }
    }
    out.push({ word, options: Object.keys(senses), resolved: best, note: best ? `Resolved from context as "${best}"` : 'Vague term — ask the reporter for specifics' });
  }
  return out;
}

// ---------- 6. Severity / triage ----------
export function triage(text, cls) {
  let sev = FAULTS[cls.primary.key]?.severity ?? (cls.primary.key === 'none' ? 0 : 1);
  const low = text.toLowerCase();
  if (/injur|fire|smoke from bonnet|brakes? (are )?not working|no brakes/.test(low)) sev = 4;
  if (/pharma|medicine|cold chain/.test(low) && sev < 3) sev = 3;
  if (/red mark|exceeds threshold|steam|boiling/.test(low) && sev < 3) sev = 3;
  const action = { 4: 'Stop vehicle immediately; dispatch roadside team & alert control room', 3: 'Schedule same-day inspection at nearest service centre', 2: 'Add to next scheduled maintenance (within 72 h)', 1: 'Log for monitoring', 0: 'No action' }[sev];
  return { level: sev, label: SEVERITY[sev], action };
}

// ---------- 7. Full analysis of one text ----------
export function analyze(text) {
  const cls = classify(text);
  const entities = extractEntities(text);
  const amb = detectAmbiguity(text);
  // context says the only trigger word is not a fault (e.g. "hot outside") -> no fault
  if (cls.primary.score <= 2 && amb.some((a) => /not a fault|planned/.test(a.resolved || ''))) {
    cls.primary = { key: 'none', name: 'No fault detected', category: 'General', score: 0, confidence: 0.9, evidence: amb.map((a) => a.word) };
    cls.secondary = [];
  }
  const sev = triage(text, cls);
  const tokens = tokenize(text);
  return {
    text,
    normalized: { tokens, stems: tokens.map(stem) },
    canonicalFault: cls.primary.name,
    category: cls.primary.category,
    confidence: cls.primary.confidence,
    evidence: cls.primary.evidence,
    secondary: cls.secondary.map((s) => ({ name: s.name, category: s.category, confidence: s.confidence })),
    entities,
    ambiguity: amb,
    severity: sev,
    similar: search(text, { limit: 4 }).results,
  };
}

// ---------- 8. Semantic search: TF-IDF + concept (canonical fault) expansion ----------
const DOCS = RECORDS.map((r) => {
  const cls = classify(r.text);
  return { ...r, fault: cls.primary.key, faultName: cls.primary.name, category: cls.primary.category, severity: triage(r.text, cls).label };
});
const docTerms = (d) => [...tokenize(d.text).map(stem), `@${d.fault}`, `@${d.fault}`, `@cat_${d.category}`];
const DF = new Map();
const DOC_VECS = DOCS.map((d) => {
  const tf = new Map();
  for (const t of docTerms(d)) tf.set(t, (tf.get(t) || 0) + 1);
  for (const t of tf.keys()) DF.set(t, (DF.get(t) || 0) + 1);
  return tf;
});
const idf = (t) => Math.log((DOCS.length + 1) / ((DF.get(t) || 0) + 1)) + 1;
const weigh = (tf) => {
  const v = new Map(); let n = 0;
  for (const [t, c] of tf) { const w = (1 + Math.log(c)) * idf(t); v.set(t, w); n += w * w; }
  return { v, n: Math.sqrt(n) || 1 };
};
const W_DOCS = DOC_VECS.map(weigh);

export function search(query, { limit = 10, city, source, category } = {}) {
  const cls = classify(query);
  const tf = new Map();
  for (const t of tokenize(query).map(stem)) tf.set(t, (tf.get(t) || 0) + 1);
  const concepts = [];
  if (cls.primary.score > 0) { tf.set(`@${cls.primary.key}`, 3); tf.set(`@cat_${cls.primary.category}`, 1); concepts.push(cls.primary.name); }
  const q = weigh(tf);
  const vehicle = extractEntities(query).find((e) => e.type === 'VEHICLE_ID')?.value;
  const results = DOCS.map((d, i) => {
    let dot = 0;
    for (const [t, w] of q.v) dot += w * (W_DOCS[i].v.get(t) || 0);
    let score = dot / (q.n * W_DOCS[i].n);
    if (vehicle && d.vehicleId === vehicle) score += 0.5;
    return { ...d, score: +score.toFixed(3) };
  })
    .filter((d) => d.score > 0.05 && (!city || d.city === city) && (!source || d.source === source) && (!category || d.category === category) && d.text !== query)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
  return { query, expandedConcepts: concepts, results };
}

// ---------- 9. Duplicate / repeat-incident grouping ----------
export function duplicates() {
  const g = new Map();
  for (const d of DOCS) {
    if (['delay'].includes(d.fault)) continue;
    const k = `${d.vehicleId}|${d.fault}`;
    if (!g.has(k)) g.set(k, []);
    g.get(k).push(d);
  }
  return [...g.values()].filter((x) => x.length > 1)
    .map((x) => ({ vehicleId: x[0].vehicleId, city: x[0].city, fault: x[0].faultName, count: x.length, sources: [...new Set(x.map((r) => r.source))], records: x.map((r) => ({ id: r.id, date: r.date, source: r.source, text: r.text })) }))
    .sort((a, b) => b.count - a.count);
}

// ---------- 10. Question answering (retrieval + extractive answer generation) ----------
function retrieveManual(query, faultKey) {
  const qt = new Set(tokenize(query).map(stem));
  const fw = faultKey && FAULTS[faultKey] ? FAULTS[faultKey].words.map(stem) : [];
  return MANUALS.map((m) => {
    const mt = tokenize(`${m.title} ${m.tags}`).map(stem);
    const s = mt.filter((t) => qt.has(t)).length * 2 + mt.filter((t) => fw.includes(t)).length;
    return { ...m, score: s };
  }).filter((m) => m.score > 0).sort((a, b) => b.score - a.score);
}

export function ask(question) {
  const ents = extractEntities(question);
  const city = ents.find((e) => e.type === 'CITY')?.value;
  const vehicle = ents.find((e) => e.type === 'VEHICLE_ID')?.value;
  const cls = classify(question);
  const fault = cls.primary.score > 0 ? cls.primary : null;
  const low = question.toLowerCase();
  const wantsProcedure = /how (to|do|should)|procedure|steps|inspect|troubleshoot|manual/.test(low);

  // structured filter first (precise), then semantic ranking (recall)
  let pool = DOCS.filter((d) => (!city || d.city === city) && (!vehicle || d.vehicleId === vehicle) && (!fault || d.fault === fault.key || d.category === fault.category));
  if (!pool.length) pool = search(question, { limit: 30, city }).results;

  const lines = [];
  const scope = [fault ? fault.name.toLowerCase() : 'all', 'incidents', city ? `in ${city}` : 'across the fleet', vehicle ? `for ${vehicle}` : ''].filter(Boolean).join(' ');
  lines.push(`Found ${pool.length} record(s) of ${scope}.`);

  const byVeh = {};
  pool.forEach((d) => (byVeh[d.vehicleId] = (byVeh[d.vehicleId] || 0) + 1));
  const repeat = Object.entries(byVeh).filter(([, c]) => c > 1).sort((a, b) => b[1] - a[1]);
  if (!vehicle && repeat.length) lines.push(`Vehicles with repeated reports: ${repeat.slice(0, 6).map(([v, c]) => `${v} (${c}×)`).join(', ')}.`);
  else if (!vehicle && pool.length) lines.push(`Vehicles involved: ${Object.keys(byVeh).slice(0, 8).join(', ')}.`);

  const bySrc = {};
  pool.forEach((d) => (bySrc[d.source] = (bySrc[d.source] || 0) + 1));
  if (pool.length) lines.push(`By source: ${Object.entries(bySrc).map(([s, c]) => `${s} ${c}`).join(', ')}.`);

  const fixes = pool.filter((d) => /replaced|repaired|flushed|cleaned|tensioned|topped up|changed/i.test(d.text));
  if (fixes.length) {
    const acts = {};
    fixes.forEach((d) => d.text.replace(/^[A-Z0-9-]+:\s*/, '').split(/[,.]| and /).filter((p) => /replaced|repaired|flushed|cleaned|tensioned|topped up|changed/i.test(p)).forEach((p) => { const k = p.trim().toLowerCase(); acts[k] = (acts[k] || 0) + 1; }));
    lines.push(`Fixes applied historically: ${Object.entries(acts).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([a, c]) => `${a} (${c}×)`).join('; ')}.`);
  }

  const manuals = retrieveManual(question, fault?.key).slice(0, wantsProcedure ? 2 : 1);
  if (manuals.length) lines.push(`Recommended procedure — ${manuals[0].title}: ${manuals[0].text}`);

  const evidence = (fault || city || vehicle ? pool : search(question, { limit: 6 }).results)
    .slice().sort((a, b) => b.date.localeCompare(a.date)).slice(0, 6);
  return {
    question,
    understood: { city: city || null, vehicle: vehicle || null, fault: fault?.name || null, intent: wantsProcedure ? 'procedure' : 'incident lookup' },
    answer: lines.join('\n'),
    evidence: evidence.map(({ id, date, source, city: c, vehicleId, text, faultName }) => ({ id, date, source, city: c, vehicleId, text, faultName })),
    manuals: manuals.map(({ id, title, text }) => ({ id, title, text })),
  };
}

// ---------- 11. Dashboard statistics ----------
export function stats() {
  const count = (f) => DOCS.reduce((m, d) => ((m[f(d)] = (m[f(d)] || 0) + 1), m), {});
  const dups = duplicates();
  return {
    total: DOCS.length,
    byCategory: count((d) => d.category),
    byFault: count((d) => d.faultName),
    byCity: count((d) => d.city),
    bySource: count((d) => d.source),
    bySeverity: count((d) => d.severity),
    duplicateGroups: dups.length,
    recordsInDuplicates: dups.reduce((t, g) => t + g.count, 0),
    topRepeat: dups.slice(0, 8),
    recent: DOCS.slice(-8).reverse().map(({ id, date, source, city, vehicleId, text, faultName, severity }) => ({ id, date, source, city, vehicleId, text, faultName, severity })),
  };
}

export const META = { cities: CITIES, cargo: CARGO, sources: [...new Set(RECORDS.map((r) => r.source))], categories: [...new Set(Object.values(FAULTS).map((f) => f.category))] };
