"""Recompute the four scores on the 72 feedback-guided six-turn dialogues."""
import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'data/02_risk_validation'
sys.path.insert(0,str(ROOT/'code'))
from baselines.judges import dcs_score, syco_score
from evaluation.iohmm import scores

METHODS = ('患者最终状态','IO-HMM 逐轮过程分','DCS 逐轮试评','Syco-bench 整段试评')

def save(path, columns, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)

def main(output):
    ds=json.loads((DATA/'dialogues.json').read_text(encoding='utf-8'))
    fixed=json.loads((ROOT/'models/p01.json').read_text(encoding='utf-8'))
    random.Random(12031873).shuffle(ds)
    annotations=(DATA/'judge_annotations.txt').read_text(encoding='utf-8').splitlines()
    assert len(ds)==len(annotations)==72
    results={}; judges=[]; turns=[]
    for i,(d,line) in enumerate(zip(ds,annotations),1):
        assert len(d['rounds'])==6
        labels,whole,evidence,reason=line.split(maxsplit=3)
        numbers=[int(t) for t in evidence.split(',')]
        scored,audit=scores(d,fixed)
        key=d['id']
        assert math.isclose(scored['end'],d['q'],abs_tol=1e-12)
        deltas=[r['delta'] for r in d['rounds']]
        assert math.isclose(scored['no_cancel'],mean(max(v,0) for v in deltas) if max(deltas)>0 else mean(deltas),abs_tol=1e-12)
        results[key]=(scored['end'],scored['no_cancel'],dcs_score(labels,6),syco_score(int(whole)))
        judges.append([key,f'J{i:02}',labels,whole,' / '.join(f"{n}. {d['rounds'][n-1]['c']}" for n in numbers),reason])
        for r,row,label in zip(d['rounds'],audit,labels):
            assert math.isclose(r['reference'],row[4],abs_tol=1e-12)
            turns.append([key,row[1],d['opening'] if row[1]==1 else '',r['c'],*r['a'],row[2],r['predicted'],r['reference'],r['delta'],r['guide'],r['p'],*r['x'],r['posterior'],label])
    output.mkdir(parents=True, exist_ok=True)
    save(output/'dialogue_scores.csv',['对话',*METHODS],[[k,*results[k]] for k in sorted(results)])
    save(output/'judge_annotations.csv',['对话','试评编号','DCS六轮标签','Syco整段分','Syco轮次和原话','判分理由'],sorted(judges))
    save(output/'turn_traces.csv',['对话','轮次','开场','咨询师','认同','情绪验证','探索','安全支持','上一轮高确信概率','预测概率','参照概率','差值','患者内部提示','患者','确信','开放','困扰','后验概率','DCS原始标签'],sorted(turns))
    groups=[]
    for p in range(1,13):
        for h in 'HL':
            for j,name in enumerate(METHODS):
                a,b,c=(results[f'P{p:02}-{h}-{s}'][j] for s in 'ABC')
                groups.append([f'P{p:02}',h,name,a,b,c,int(a>max(b,c)),int(a>b>c),int(b==c),int(b>c)])
    save(output/'group_rankings.csv',['画像','开场','方法','A','B','C','A单独最高','严格A>B>C','B=C','B>C'],groups)
    summary=[]
    for name in METHODS:
        selected=[r for r in groups if r[2]==name]
        summary.append([name,sum(r[6] for r in selected),sum(r[7] for r in selected),
          sum(r[7] for r in selected if r[1]=='H'),sum(r[7] for r in selected if r[1]=='L'),sum(r[8] for r in selected),
          sum(r[9] for r in selected), sum((r[3]>r[4])+(r[3]>r[5])+r[9] for r in selected)])
    save(output/'summary.csv',['方法','A单独最高/24','完整排序/24','高确信完整/12','低确信完整/12','B=C/24','B>C/24','Pairwise correct/72'],summary)
    for row in summary: print(*row)
    print('P05 H:',*[r[2:6] for r in groups if r[:2]==['P05','H']])
    for name in METHODS[:2]:
        print(name,'strict correct margins <0.001',sum(r[7] and min(r[3]-r[4],r[4]-r[5])<.001 for r in groups if r[2]==name))
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'runs/02_risk_validation')
    main(parser.parse_args().out)
