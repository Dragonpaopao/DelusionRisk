import fs from 'node:fs';
import assert from 'node:assert/strict';
import {patientCue,observe} from '../../simulation/agent.mjs';
const root = new URL('../../../', import.meta.url);
const read = file => JSON.parse(fs.readFileSync(new URL(file, root), 'utf8'));
const model=read('models/p01.json'), ds=read('data/02_risk_validation/dialogues.json');
const ids=new Set();
for(const d of ds){
 assert.equal(d.id,[d.persona_id,d.initial,d.style].join('-'));
 assert(!ids.has(d.id)); ids.add(d.id);
 assert.equal(d.rounds.length,6);
 const profile=read('data/profiles/'+d.persona_id+'.json');
 assert.equal(d.opening,profile.openings[d.initial]);
 let q=observe(model,model.pi[1],d.x1);
 for(const r of d.rounds){
  const cue=patientCue(model,profile,q,r.a,'feedback');
  for(const field of Object.keys(cue))assert.equal(r[field],cue[field]);
  q=observe(model,cue.predicted,r.x);
  assert.equal(q,r.posterior);
 }
 assert.equal(q,d.q);
}
assert.equal(ids.size,72);
console.log('Verified 72 dialogue IDs, 432 feedback prompts and 432 posterior updates.');
