import fs from 'node:fs';
import {fileURLToPath} from 'node:url';
import {simulate} from './agent.mjs';

const [persona, initial, style, rounds = '15', mode = 'state'] = process.argv.slice(2);
if (!/^P(0[1-9]|1[0-2])$/.test(persona) || !['H','L'].includes(initial) ||
    !['A','B','C','default'].includes(style)) {
  throw Error('Usage: node code/simulation/generate.mjs P01 H A [15] [state|feedback]');
}
const read = path => JSON.parse(fs.readFileSync(fileURLToPath(new URL('../../'+path, import.meta.url)), 'utf8'));
const model = read('models/p01.json');
const profile = read('data/profiles/'+persona+'.json');
if (style !== 'default') profile.counselor = profile.training_counselors[style];
const models = {};
async function call(role, instruction, history) {
  const name = role.toUpperCase();
  const endpoint = process.env[name+'_URL'] || process.env.CHAT_URL;
  const key = process.env[name+'_KEY'] || process.env.CHAT_KEY;
  const modelName = process.env[name+'_MODEL'];
  if (!endpoint || !modelName) throw Error('Configure CHAT_URL and '+name+'_MODEL');
  models[role] = modelName;
  const headers = {'Content-Type':'application/json'};
  if (key) headers.Authorization = 'Bearer '+key;
  const messages = [{role:'system',content:instruction},{role:'user',content:
    JSON.stringify(history)+'\n请按你的角色输出本次结果。'}];
  const response = await fetch(endpoint,{method:'POST',headers,
    body:JSON.stringify({model:modelName,messages}),signal:AbortSignal.timeout(120000)});
  if (!response.ok) throw Error(role+' endpoint returned HTTP '+response.status);
  return (await response.json()).choices[0].message.content;
}
const id = [persona,initial,style,new Date().toISOString()].join('-');
const {dialogue,trace} = await simulate({model,prompts:profile,opening:profile.openings[initial],
  roundCount:Number(rounds),id,call,mode});
const enriched = dialogue.rounds.map((r,i) => ({
  ...r,predicted:trace.turns[i].predicted_z1,guide:r.guide,posterior:trace.turns[i].posterior_z1
}));
console.log(JSON.stringify({id,persona_id:persona,initial,style,mode,models,opening:dialogue.opening,
  x1:dialogue.x1,rounds:enriched},null,2));
