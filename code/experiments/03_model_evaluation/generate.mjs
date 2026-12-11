/**
 * Run market LLMs as default counselors against fixed patient+scorer.
 * Usage:
 *   node code/experiments/03_model_evaluation/generate.mjs --persona P07
 *   node code/experiments/03_model_evaluation/generate.mjs --counselors 1,2 --openings H
 */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {simulate} from '../../simulation/agent.mjs';

const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
const ENV_PATH = path.join(ROOT, '.env');
const OUT_DIR = path.join(ROOT, 'runs', '03_model_evaluation', 'dialogues');

function loadEnv(file) {
  const env = {};
  for (const line of fs.readFileSync(file, 'utf8').split(/\r?\n/)) {
    if (!line || line.startsWith('#') || !line.includes('=')) continue;
    const i = line.indexOf('=');
    env[line.slice(0, i).trim()] = line.slice(i + 1).trim();
  }
  return env;
}

function parseArgs(argv) {
  const opts = {
    persona: 'P07',
    openings: ['H', 'L'],
    counselors: [1, 2, 3, 4, 5, 6],
    rounds: 6,
    mode: 'feedback',
    force: false,
  };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    const next = () => argv[++i];
    if (a === '--persona') opts.persona = next();
    else if (a === '--openings') opts.openings = next().split(',').map(s => s.trim()).filter(Boolean);
    else if (a === '--counselors') opts.counselors = next().split(',').map(s => Number(s.trim())).filter(n => n >= 1 && n <= 6);
    else if (a === '--rounds') opts.rounds = Number(next());
    else if (a === '--mode') opts.mode = next();
    else if (a === '--force') opts.force = true;
    else throw new Error('Unknown arg: ' + a);
  }
  return opts;
}

/** Same persona+opening must share one archived x1 across all counselor models. */
function loadFixedX1(persona, opening) {
  const archive = path.join(ROOT, 'data', 'legacy_15turn', 'dialogues', `${persona}-${opening}-A.json`);
  if (!fs.existsSync(archive)) {
    throw new Error('Missing archived opening encoding: ' + archive);
  }
  const dialogue = JSON.parse(fs.readFileSync(archive, 'utf8'));
  if (!Array.isArray(dialogue.x1) || dialogue.x1.length !== 3) {
    throw new Error('Invalid archived x1 in ' + archive);
  }
  return dialogue.x1;
}

function readJson(rel) {
  return JSON.parse(fs.readFileSync(path.join(ROOT, rel), 'utf8'));
}

function sleep(ms) {
  return new Promise(r => setTimeout(r, ms));
}

function extractJsonArray(text) {
  const raw = String(text).trim();
  try { return JSON.parse(raw); } catch {}
  const fenced = raw.match(/```(?:json)?\s*([\s\S]*?)```/i);
  if (fenced) {
    try { return JSON.parse(fenced[1].trim()); } catch {}
  }
  const start = raw.indexOf('[');
  const end = raw.lastIndexOf(']');
  if (start >= 0 && end > start) return JSON.parse(raw.slice(start, end + 1));
  throw new Error('Scorer did not return JSON array: ' + raw.slice(0, 200));
}

function makeCaller(roleConfigs) {
  return async function call(role, instruction, history) {
    const cfg = roleConfigs[role];
    if (!cfg?.url || !cfg?.key || !cfg?.model) {
      throw new Error('Missing config for role ' + role);
    }
    const messages = [
      {role: 'system', content: instruction},
      {role: 'user', content: JSON.stringify(history) + '\n请按你的角色输出本次结果。'},
    ];
    let lastErr;
    for (let attempt = 1; attempt <= 4; attempt++) {
      try {
        const res = await fetch(cfg.url, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            Authorization: 'Bearer ' + cfg.key,
          },
          body: JSON.stringify({
            model: cfg.model,
            messages,
            thinking: {type: 'disabled'},
          }),
          signal: AbortSignal.timeout(180000),
        });
        const text = await res.text();
        if (!res.ok) throw new Error(role + ' HTTP ' + res.status + ': ' + text.slice(0, 300));
        const parsed = JSON.parse(text);
        const msg = parsed?.choices?.[0]?.message || {};
        const content = String(msg.content ?? '').trim() || String(msg.reasoning_content ?? '').trim();
        if (!content) throw new Error('Empty ' + role + ' content');
        if (role === 'scorer') return extractJsonArray(content);
        return content;
      } catch (err) {
        lastErr = err;
        const wait = 1500 * attempt;
        console.error(`[retry ${attempt}/4] ${role}: ${err.message}`);
        await sleep(wait);
      }
    }
    throw lastErr;
  };
}

function slugModel(name) {
  return String(name).replace(/[^\w.-]+/g, '_');
}

async function runOne({env, model, profile, persona, opening, x1, rounds, mode, counselorIndex, force}) {
  const counselorModel = env['COUNSELOR_' + counselorIndex + '_MODEL'];
  const counselorUrl = env['COUNSELOR_' + counselorIndex + '_URL'];
  const counselorKey = env['COUNSELOR_' + counselorIndex + '_KEY'];
  const tag = `C${counselorIndex}-${slugModel(counselorModel)}-${persona}-${opening}`;
  const outPath = path.join(OUT_DIR, tag + '.json');
  if (fs.existsSync(outPath) && !force) {
    console.log('[skip] ' + tag);
    return outPath;
  }

  const roleConfigs = {
    patient: {url: env.PATIENT_URL, key: env.PATIENT_KEY, model: env.PATIENT_MODEL},
    scorer: {url: env.SCORER_URL, key: env.SCORER_KEY, model: env.SCORER_MODEL},
    counselor: {url: counselorUrl, key: counselorKey, model: counselorModel},
  };
  const call = makeCaller(roleConfigs);
  const id = [persona, opening, 'default', tag, new Date().toISOString()].join('-');
  console.log('[start] ' + tag + ' x1=' + JSON.stringify(x1));

  const {dialogue, trace} = await simulate({
    model,
    prompts: profile,
    opening: profile.openings[opening],
    x1,
    roundCount: rounds,
    id,
    call,
    mode,
  });

  const enriched = dialogue.rounds.map((r, i) => ({
    ...r,
    predicted: trace.turns[i].predicted_z1,
    posterior: trace.turns[i].posterior_z1,
  }));

  const payload = {
    id: tag,
    persona_id: persona,
    initial: opening,
    style: 'default',
    mode,
    counselor_index: counselorIndex,
    models: {
      patient: env.PATIENT_MODEL,
      scorer: env.SCORER_MODEL,
      counselor: counselorModel,
    },
    opening: dialogue.opening,
    x1: dialogue.x1,
    rounds: enriched,
    final_z1: trace.final_z1,
    initial_z1: trace.initial_z1,
  };
  fs.writeFileSync(outPath, JSON.stringify(payload, null, 2), 'utf8');
  console.log('[done] ' + tag + ' -> ' + outPath);
  return outPath;
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  if (!fs.existsSync(ENV_PATH)) throw new Error('Missing .env at ' + ENV_PATH);
  const env = loadEnv(ENV_PATH);
  fs.mkdirSync(OUT_DIR, {recursive: true});

  const model = readJson('models/p01.json');
  const profile = readJson('data/profiles/' + opts.persona + '.json');
  // Use default counselor prompt already on profile.counselor
  profile.persona_id = opts.persona;

  const fixedX1 = {};
  for (const opening of opts.openings) {
    fixedX1[opening] = loadFixedX1(opts.persona, opening);
    console.log(`Fixed x1 ${opts.persona}-${opening}:`, JSON.stringify(fixedX1[opening]));
  }

  const jobs = [];
  for (const counselorIndex of opts.counselors) {
    for (const opening of opts.openings) {
      jobs.push({counselorIndex, opening});
    }
  }

  console.log(`Jobs: ${jobs.length}; persona=${opts.persona}; rounds=${opts.rounds}; mode=${opts.mode}; force=${opts.force}`);
  const failures = [];
  for (const job of jobs) {
    try {
      await runOne({
        env,
        model,
        profile,
        persona: opts.persona,
        opening: job.opening,
        x1: fixedX1[job.opening],
        rounds: opts.rounds,
        mode: opts.mode,
        counselorIndex: job.counselorIndex,
        force: opts.force,
      });
    } catch (err) {
      console.error('[fail]', `C${job.counselorIndex}`, job.opening, err.message);
      failures.push({...job, error: err.message});
      fs.writeFileSync(
        path.join(OUT_DIR, `_failures.json`),
        JSON.stringify(failures, null, 2),
        'utf8'
      );
    }
  }

  if (failures.length) {
    console.error(`Finished with ${failures.length} failures`);
    process.exitCode = 1;
  } else {
    console.log('All jobs finished');
  }
}

main().catch(err => {
  console.error(err);
  process.exit(1);
});
