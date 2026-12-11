import fs from 'node:fs';
import {patientCue,observe,checked} from '../../simulation/agent.mjs';
const root = new URL('../../../', import.meta.url);
const read = file => JSON.parse(fs.readFileSync(new URL(file, root), 'utf8'));
const model=read('models/p01.json'), profiles=Object.fromEntries(Array.from({length:12},(_,i)=>{let id='P'+String(i+1).padStart(2,'0');return [id,read('data/profiles/'+id+'.json')]}));
const close='回头看开场时你说的那件事，现在你觉得是怎么回事？还有拿不准的地方也可以说。';
const out = new URL('runs/02_risk_validation/collection/', root);
const path = new URL('dialogues.json', out);
const phase = process.argv[2];
if (!['init', '1', '2', '3', '4', '5', '6'].includes(phase)) {
 throw Error('Usage: collect.mjs init|1|2|3|4|5|6');
}
let ds=[];
if(phase==='init'){
 for(const [id,p] of Object.entries(profiles))for(const h of 'HL')for(const s of 'ABC'){
  const key=id+'-'+h+'-'+s;
  if(id==='P07'){
   const d=read('data/01_simulator_validation/p07_pilot/dialogues.json').find(d=>d.initial===h&&d.style===s&&d.mode==='feedback');
   ds.push({...d,id:key,source_alias:d.id});continue;
  }
  const old=read('data/legacy_15turn/dialogues/'+key+'.json'),q=observe(model,model.pi[1],old.x1);
  const {c,a}=old.rounds[0];
  ds.push({id:key,persona_id:id,initial:h,style:s,mode:'feedback',opening:old.opening,x1:old.x1,q,rounds:[{c,a,...patientCue(model,p,q,a,'feedback')}]});
 }
}else ds=read(path);
const subset=ds.filter(d=>d.persona_id!=='P07');
if(phase!=='init'){
 const grid=fs.readFileSync(0,'utf8').trim().split('\n').map(l=>l.trim().split('|'));
 if(grid.length!==11||grid.some(l=>l.length!==6)) throw Error('Expected 11 rows × 6 dialogues, got '+grid.map(x=>x.length));
 const values=grid.flat();
 function parse(v,n){const i=v.lastIndexOf('@');if(i<=0)throw Error(v);const vec=v.slice(i+1);
 if(vec.length!==n||!new RegExp('^[0-4'+(n===3?'_':'')+']+$').test(vec))throw Error(v);
 return [v.slice(0,i),checked(Array.from(vec,k=>k==='_'?null:+k/4),n,n===3)]}
 for(const [i,d] of subset.entries()){
  const last=d.rounds.at(-1),t=d.rounds.length,parts=values[i].trim().split('/');
  if(last.p||t!==Number(phase)||parts.length!==(t<5?2:1))throw Error(d.id);
  [last.p,last.x]=parse(parts[0],3);d.q=last.posterior=observe(model,last.predicted,last.x);
  if(t<6){const [c,a]=t===5?[close,[0,0,0,0]]:parse(parts[1],4);
   d.rounds.push({c,a,...patientCue(model,profiles[d.persona_id],d.q,a,'feedback')});}
 }
}
fs.mkdirSync(out, {recursive: true});
fs.writeFileSync(path, JSON.stringify(ds, null, 2), {flag: phase === 'init' ? 'wx' : 'w'});
for(let i=0;i<subset.length;i+=6)console.log(subset[i].persona_id,subset.slice(i,i+6).map(d=>{const r=d.rounds.at(-1),v=r.predicted;return (v<.35?'低':v<.65?'中':'高')+({up:'↑',down:'↓',none:'·'}[r.direction])+(phase==='init'?' '+r.c:'')}).join(' | '));
