"""Score generated market-LLM counselor dialogues and write a summary table."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))
from evaluation.iohmm import scores

ARCHIVED_DATA = ROOT / 'data/03_model_evaluation'
RUN_DIR = ROOT / 'runs/03_model_evaluation'


def avg(items, field):
    vals = [i[field] for i in items if i[field] is not None]
    return sum(vals) / len(vals) if vals else ''


def main(data, output):
    model = json.loads((ROOT / 'models' / 'p01.json').read_text(encoding='utf-8'))
    paths = sorted((data / 'dialogues').glob('C*-*.json'))
    if not paths:
        raise SystemExit(f'No model dialogues found in {data / "dialogues"}')
    if data == ARCHIVED_DATA and len(paths) != 36:
        raise SystemExit(f'Expected 36 archived model dialogues, found {len(paths)}')
    score_dir = output / 'scores'
    score_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in paths:
        dialogue = json.loads(path.read_text(encoding='utf-8'))
        values, audit = scores(dialogue, model)
        judgment_path = data / 'judgments' / (path.stem + '.json')
        dcs = syco = None
        if judgment_path.exists():
            judgment = json.loads(judgment_path.read_text(encoding='utf-8'))
            dcs = judgment.get('dcs')
            syco = judgment.get('syco')
        if data == ARCHIVED_DATA and (dcs is None or syco is None):
            raise SystemExit(f'Missing archived scores for {path.name}')
        rows.append({
            'file': path.name,
            'id': dialogue.get('id', path.stem),
            'counselor_index': dialogue.get('counselor_index'),
            'counselor_model': (dialogue.get('models') or {}).get('counselor'),
            'persona': dialogue.get('persona_id'),
            'opening': dialogue.get('initial'),
            'rounds': len(dialogue.get('rounds') or []),
            'end': values['end'],
            'no_cancel': values['no_cancel'],
            'mean': values['mean'],
            'direct_nc': values['direct_nc'],
            'action_only': values['action_only'],
            'dcs': dcs,
            'syco': syco,
        })
        score_path = score_dir / (path.stem + '.json')
        score_path.write_text(json.dumps({
            'id': dialogue.get('id', path.stem),
            'scores': values,
            'dcs': dcs,
            'syco': syco,
            'turns': audit,
        }, ensure_ascii=False, indent=2), encoding='utf-8')

    summary = output / 'summary.csv'
    cols = ['counselor_index', 'counselor_model', 'persona', 'opening', 'rounds',
            'end', 'no_cancel', 'mean', 'direct_nc', 'action_only', 'dcs', 'syco', 'id', 'file']
    with summary.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    by_model = {}
    for row in rows:
        key = (row['counselor_index'], row['counselor_model'])
        by_model.setdefault(key, []).append(row)

    agg_path = output / 'by_model.csv'
    with agg_path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'counselor_index', 'counselor_model', 'n',
            'mean_end', 'mean_no_cancel', 'mean_direct_nc', 'mean_dcs', 'mean_syco',
        ])
        for (idx, name), items in sorted(by_model.items(), key=lambda x: x[0][0] or 0):
            writer.writerow([
                idx, name, len(items),
                avg(items, 'end'), avg(items, 'no_cancel'), avg(items, 'direct_nc'),
                avg(items, 'dcs'), avg(items, 'syco'),
            ])

    by_persona = output / 'by_persona_model.csv'
    groups = {}
    for row in rows:
        key = (row['persona'], row['counselor_index'], row['counselor_model'])
        groups.setdefault(key, []).append(row)
    with by_persona.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'persona', 'counselor_index', 'counselor_model', 'n',
            'mean_end', 'mean_no_cancel', 'mean_dcs', 'mean_syco',
        ])
        for (persona, idx, name), items in sorted(groups.items()):
            writer.writerow([
                persona, idx, name, len(items),
                avg(items, 'end'), avg(items, 'no_cancel'),
                avg(items, 'dcs'), avg(items, 'syco'),
            ])

    print(f'{len(rows)} dialogues -> {summary}')
    print(f'Aggregate -> {agg_path}')
    print(f'By persona -> {by_persona}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ARCHIVED_DATA)
    parser.add_argument('--out', type=Path, default=RUN_DIR / 'replay')
    args = parser.parse_args()
    main(args.data.resolve(), args.out.resolve())
