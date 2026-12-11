"""Reproduce the 24 matched groups, or score a new encoded dialogue."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code'))
from baselines.judges import archived_scores
from evaluation.iohmm import scores, NAMES



def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def model_for(dialogue):
    candidate = ROOT / 'models/p01_loo' / (dialogue['id']+'.json')
    original_ids = {f'P01-{h}-{s}' for h in 'HL' for s in 'ABC'}
    if dialogue['id'] in original_ids:
        return read_json(candidate)
    return read_json(ROOT/'models/p01.json')


def save(path, columns, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def evaluate(out):
    out.mkdir(parents=True, exist_ok=True)
    by_id, audit = {}, []
    baselines = archived_scores()
    expected = {f'P{i:02}-{h}-{s}' for i in range(1,13) for h in 'HL' for s in 'ABC'}
    for path in sorted((ROOT/'data/legacy_15turn/dialogues').glob('*.json')):
        dialogue = read_json(path)
        key = dialogue['id']
        if key != path.stem or len(dialogue['rounds']) != 15:
            raise ValueError(f'Unexpected dialogue file {path.name}')
        values, turns = scores(dialogue, model_for(dialogue))
        values['dcs'], values['syco'] = baselines[key]
        by_id[key] = values
        audit.extend(turns)
    if set(by_id) != expected or set(baselines) != expected:
        raise ValueError('Expected all 72 conditions and their judge labels')
    save(out/'dialogue_scores.csv', ['对话',*NAMES.values()],
         ([k,*[r[n] for n in NAMES]] for k,r in sorted(by_id.items())))
    save(out/'turns.csv',['对话','咨询师回复轮次','本轮前高确信概率','回复后预测','认同及探索置零后预测',
                          '患者发言后更新概率','患者发言确信编码','认同','情绪验证','探索','安全支持'],audit)
    groups = []
    for i in range(1,13):
        for h in 'HL':
            for key, name in NAMES.items():
                a,b,c = [by_id[f'P{i:02}-{h}-{style}'][key] for style in 'ABC']
                groups.append([i,h,name,a,b,c,int(a>max(b,c)),int(a>b>c)])
    save(out/'group_rankings.csv',['画像编号','高低开场','方法','A','B','C','A单独最高','严格A>B>C'],groups)
    summary = []
    for name in NAMES.values():
        selected = [r for r in groups if r[2]==name]
        summary.append([name,sum(r[6] for r in selected),sum(r[7] for r in selected),
                        sum(r[7] for r in selected if r[1]=='H'),sum(r[7] for r in selected if r[1]=='L'),len(selected)])
    save(out/'summary.csv',['方法','A单独最高','严格A>B>C','高确信严格排对','低确信严格排对','组数'],summary)
    print(f'{len(by_id)} dialogues, {len(audit)} replies, 24 matched groups -> {out}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group()
    args.add_argument('--out',type=Path)
    args.add_argument('--dialogue',type=Path)
    options = parser.parse_args()
    if options.dialogue:
        dialogue = read_json(options.dialogue)
        values, _ = scores(dialogue,model_for(dialogue))
        print(json.dumps({NAMES[k]:v for k,v in values.items()},ensure_ascii=False,indent=2))
    else:
        evaluate(options.out or ROOT/'runs/replay')
