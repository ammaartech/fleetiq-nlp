import { analyze, search, ask, stats } from '../lib/nlp.js';
const samples = ['Engine temperature is very high.', 'Motor is getting heated.', 'Vehicle is overheating.', 'Temperature indicator has crossed the red mark.', 'Coolant is boiling.', 'Engine becomes hot after travelling 50 km.', 'Battery voltage is 11.2V on KA01AB1234 in Bangalore', 'Vehicle stopped suddenly', 'Brakes not working, pedal spongy', 'It is very hot outside today'];
for (const s of samples) { const a = analyze(s); console.log(a.canonicalFault.padEnd(28), a.severity.label.padEnd(8), '|', s, '|', a.entities.map(e=>e.type+':'+e.value).join(' '), a.ambiguity.map(x=>x.word+'->'+x.resolved).join(' ')); }
console.log('\nSEARCH "coolant boiling":', search('coolant boiling').results.slice(0,4).map(r=>r.text));
const q = ask('Which Chennai vehicles had repeated overheating and what fixed it?'); console.log('\nASK:\n'+q.answer);
const s = stats(); console.log('\nSTATS', s.total, s.duplicateGroups, s.byCategory);
