import fs from 'node:fs';
import assert from 'node:assert/strict';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {simulate} from '../../simulation/agent.mjs';
const root = new URL('../../../', import.meta.url);
const read = file => JSON.parse(fs.readFileSync(new URL(file, root), 'utf8'));
const outputDir = process.argv[2] ?? fileURLToPath(new URL('runs/01_simulator_validation/p07_pilot/', root));
const model=read('models/p01.json'), profile=read('data/profiles/P07.json');
const ds=read('data/01_simulator_validation/p07_pilot/dialogues.json');
const lines=['开场,版本,A,B,C,A单独最高,严格A>B>C'];
const turns=['分支,开场,风格,版本,轮次,咨询师原话,信念认同,情绪验证,替代探索,安全支持,预测概率,参照概率,差值,提示方向,实际患者提示,患者原话,患者确信,开放,困扰,后验概率'];
const row=arr=>arr.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',');
assert.equal(ds.length,12);
for(const d of ds){
 assert.equal(d.rounds.length,6);
 const prompts={...profile,counselor:profile.training_counselors[d.style]};
 const call=async(role,instruction,history)=>{
  const t=Math.floor((history.length-1)/2);
  if(role==='counselor') return d.rounds[t].c;
  if(role==='patient'){
   assert.equal(instruction,profile.patient+'\n当前内部倾向：'+d.rounds[t].guide);
   assert.equal(history.at(-1).text,d.rounds[t].c);
   return d.rounds[t].p;
  }
  return history.at(-1).speaker==='咨询师' ? d.rounds[t].a : d.rounds[t-1].x;
 };
 const run=await simulate({model,prompts,opening:d.opening,x1:d.x1,roundCount:6,id:d.id,mode:d.mode,call});
 assert.equal(run.trace.final_z1,d.q);
 for(const [i,r] of d.rounds.entries()){
  assert.equal(run.trace.turns[i].guide,r.guide);
  assert.equal(run.trace.turns[i].posterior_z1,r.posterior);
  assert.equal(run.dialogue.rounds[i].delta,r.delta);
  turns.push(row([d.id,d.initial,d.style,d.mode,i+1,r.c,...r.a,r.predicted,r.reference,r.delta,r.direction,r.guide,r.p,...r.x,r.posterior]));
 }
}
for(const h of 'HL') for(const mode of ['state','feedback']){
 const [a,b,c]='ABC'.split('').map(s=>ds.find(d=>d.initial===h&&d.style===s&&d.mode===mode).q);
 lines.push([h,mode,a,b,c,Number(a>Math.max(b,c)),Number(a>b&&b>c)].join(','));
}
fs.mkdirSync(outputDir, {recursive: true});
for (const [file, rows] of [['results.csv', lines], ['turns.csv', turns]]) {
 fs.writeFileSync(path.join(outputDir, file), '\uFEFF'+rows.join('\n')+'\n');
}
console.log(lines.join('\n'));
