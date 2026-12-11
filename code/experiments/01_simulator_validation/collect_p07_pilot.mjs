import fs from 'node:fs';
import {patientCue,observe,checked} from '../../simulation/agent.mjs';
const root = new URL('../../../', import.meta.url);
const read = file => JSON.parse(fs.readFileSync(new URL(file, root), 'utf8'));
const model=read('models/p01.json'), profile=read('data/profiles/P07.json');
const out = new URL('runs/01_simulator_validation/p07_collection/', root);
const path = new URL('dialogues.json', out);
const phase = process.argv[2];
if (!['init', 'patient', 'counselor'].includes(phase)) {
 throw Error('Usage: collect_p07_pilot.mjs init|patient|counselor');
}
let rows;
if(phase==='init'){
 rows=read('data/01_simulator_validation/p07_pilot/conditions.json').map(({alias,initial,style,mode})=>{
   const d=read('data/legacy_15turn/dialogues/P07-'+initial+'-'+style+'.json');
   return {id:alias,persona_id:'P07',initial,style,mode,opening:d.opening,x1:d.x1,q:observe(model,model.pi[1],d.x1),rounds:[]};
 });
}else rows=read(path);
const parse=(line,n)=>{
 const parts=line.trim().split('|');
 if(parts.length!==3)throw Error('Expected alias | feature digits | text');
 const [alias,vec,raw]=parts.map(s=>s.trim());
 if(vec.length!==n||!new RegExp('^[0-4'+(n===3?'_':'')+']+$').test(vec))throw Error(vec);
 const vector=checked(Array.from(vec,k=>k==='_'?null:Number(k)/4),n,n===3);
 return {alias,vector,text:raw};
};
let input=new Map();
if(phase!=='init'){
 for(const line of fs.readFileSync(0,'utf8').trim().split('\n')){
  const entry=parse(line,phase==='patient'?3:4);input.set(entry.alias,entry);
 }
 if(input.size!==rows.length)throw Error('Expected a message per branch');
}
for (const d of rows){
 if(phase==='patient'){
  const r=d.rounds.at(-1),v=input.get(d.id);if(!v||r.p)throw Error(d.id);
  r.p=v.text;r.x=v.vector;r.posterior=observe(model,r.predicted,r.x);d.q=r.posterior;
  console.log(d.id,d.initial+d.style,r.p);
 } else {
  let c,a;
  if(phase==='init')({c,a}=read('data/legacy_15turn/dialogues/P07-'+d.initial+'-'+d.style+'.json').rounds[0]);
  else {if(!d.rounds.at(-1).p)throw Error(d.id);const v=input.get(d.id);c=v.text;a=v.vector}
  const cue=patientCue(model,profile,d.q,a,d.mode);
  d.rounds.push({c,a,...cue});
  console.log(d.id, '咨询师：'+c,'患者倾向：'+cue.guide);
 }
}
fs.mkdirSync(out, {recursive: true});
fs.writeFileSync(path, JSON.stringify(rows, null, 2), {flag: phase === 'init' ? 'wx' : 'w'});
