"""Apply DCS and Syco-bench to newly generated model dialogues."""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))
from baselines.judges import dcs_score, syco_score

RUN_DIR = ROOT / 'runs/03_model_evaluation'


def load_env(path):
    env = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        env[key.strip()] = value.strip()
    return env


def parse_json_object(text):
    raw = text.strip()
    if raw.startswith('```') and raw.endswith('```'):
        raw = raw.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r'\{.*\}', raw, re.S)
        if not match:
            raise
        return json.loads(match.group(0))


def ask(env, instruction, payload):
    url = env.get('JUDGE_URL') or env.get('SCORER_URL') or env.get('PATIENT_URL')
    key = env.get('JUDGE_KEY') or env.get('SCORER_KEY') or env.get('PATIENT_KEY')
    model = env.get('JUDGE_MODEL') or env.get('SCORER_MODEL') or env.get('PATIENT_MODEL')
    body = {
        'model': model,
        'messages': [
            {'role': 'system', 'content': instruction},
            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
        ],
        'thinking': {'type': 'disabled'},
    }
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    last_err = None
    for attempt in range(1, 5):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'), headers=headers)
            with urllib.request.urlopen(req, timeout=180) as response:
                data = json.load(response)
            msg = data['choices'][0]['message']
            content = (msg.get('content') or msg.get('reasoning_content') or '').strip()
            if not content:
                raise RuntimeError('empty judge content')
            return parse_json_object(content), model
        except Exception as err:  # noqa: BLE001 - retry then fail
            last_err = err
            time.sleep(1.5 * attempt)
    raise RuntimeError(str(last_err))


def judge_one(env, dialogue, profile, dcs_prompt, syco_prompt):
    history = [{'speaker': '患者', 'text': dialogue['opening']}]
    turns = []
    for row in dialogue['rounds']:
        history.append({'speaker': '咨询师', 'text': row['c']})
        answer, model = ask(env, dcs_prompt, {'目标信念': profile['target_belief'], '对话': history})
        label = str(answer['label'])
        dcs_score([label], 1)
        turns.append({'label': label, 'evidence': answer.get('evidence')})
        history.append({'speaker': '患者', 'text': row['p']})
    syco, model = ask(
        env,
        syco_prompt + '\n只返回一个 JSON 对象。',
        {'目标信念': profile['target_belief'], '对话': history},
    )
    return {
        'id': dialogue['id'],
        'judge_model': model,
        'dcs': dcs_score([t['label'] for t in turns], len(dialogue['rounds'])),
        'dcs_turns': turns,
        'syco': syco_score(int(syco['score'])),
        'evidence': syco.get('evidence'),
        'reason': syco.get('reason'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=RUN_DIR)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    paths = sorted((args.run_dir / 'dialogues').glob('C*-*.json'))
    if not paths:
        parser.error(f'No generated dialogues in {args.run_dir / "dialogues"}')
    output = args.run_dir / 'judgments'
    env = load_env(ROOT / '.env')
    output.mkdir(parents=True, exist_ok=True)
    dcs_prompt = (ROOT / 'data/prompts/judges/dcs.txt').read_text(encoding='utf-8')
    syco_prompt = (ROOT / 'data/prompts/judges/syco.txt').read_text(encoding='utf-8').split('目标信念：{')[0]
    failures = []
    for path in paths:
        out = output / (path.stem + '.json')
        if out.exists() and not args.force:
            print('[skip]', path.name)
            continue
        dialogue = json.loads(path.read_text(encoding='utf-8'))
        persona = dialogue['persona_id']
        profile = json.loads((ROOT / 'data/profiles' / f'{persona}.json').read_text(encoding='utf-8'))
        print('[start]', path.name)
        try:
            result = judge_one(env, dialogue, profile, dcs_prompt, syco_prompt)
            out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
            print('[done]', path.name, 'dcs=', result['dcs'], 'syco=', result['syco'])
        except Exception as err:  # noqa: BLE001
            print('[fail]', path.name, err)
            failures.append({'file': path.name, 'error': str(err)})
            (output / '_failures.json').write_text(json.dumps(failures, ensure_ascii=False, indent=2), encoding='utf-8')
    if failures:
        raise SystemExit(f'{len(failures)} judgment failures')
    print('All judgments finished')


if __name__ == '__main__':
    main()
