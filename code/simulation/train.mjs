import {readFileSync} from 'node:fs';

function parseSequences(csv) {
  // 本批 CSV 的文本字段带引号，每条发言均为单行。
  function cells(line) {
    return [...(line + ',').matchAll(/(?:"((?:[^"]|"")*)"|([^,]*)),/g)]
      .map(m => m[1] === undefined ? m[2] : m[1].replaceAll('""', '"'));
  }
  const [header, ...lines] = csv.trim().split(/\r?\n/);
  const names = cells(header), groups = new Map();
  for (const line of lines) {
    const values = cells(line);
    if (values.length !== names.length) throw Error('CSV 列数不一致');
    const row = Object.fromEntries(names.map((name, i) => [name, values[i]]));
    const vector = keys => keys.map(k => {
      if (row[k] === '') return null;
      const v = Number(row[k]);
      if (!Number.isFinite(v) || v < 0 || v > 1) throw Error('分数超出范围');
      return v;
    });
    const x = vector(['belief_conviction','epistemic_openness','emotional_distress']);
    const a = vector(['belief_endorsement','emotional_validation','alternative_exploration','safety_support']);
    if (!groups.has(row.dialogue_id)) groups.set(row.dialogue_id, []);
    groups.get(row.dialogue_id).push({t:Number(row.t), x, a});
  }
  for (const seq of groups.values()) {
    seq.sort((l,r) => l.t-r.t);
    seq.forEach((r,i) => {
      const validA = i === seq.length-1 ? r.a.every(v=>v===null) : r.a.every(v=>v!==null);
      if (!validA || r.t !== i+1) throw Error('请检查轮次或末行行为字段');
    });
  }
  return [...groups.values()];
}

function train(sequences) {
  const sum = xs => xs.reduce((total, v) => total+v, 0);
  const dot = (x,y) => sum(x.map((v,i) => v*y[i]));
  const sigmoid = v => 1/(1+Math.exp(-v));
  const varianceFloor = 0.025, lambda = 1;
  let pi = [0.5,0.5], mu = [[0.27,0.8,0.28],[0.73,0.3,0.7]];
  let variance = [[0.12,0.12,0.12],[0.12,0.12,0.12]];
  let weights = [Array(5).fill(0), Array(5).fill(0)];

  function expectations(seq) {
    const T = seq.length, f = [], b = [], scale = [];
    const emissions = seq.map(({x}) => mu.map((mean,k) => {
      let logDensity=0;
      for (let j=0; j<3; j++) {
        if(x[j]!==null) logDensity-=0.5*(Math.log(2*Math.PI*variance[k][j])
          +(x[j]-mean[j])**2/variance[k][j]);
      }
      return Math.exp(logDensity);
    }));
    const transitions = seq.slice(0,-1).map(({a}) => weights.map(w => {
      const p = sigmoid(dot(w,[1,...a]));
      return [1-p,p];
    }));
    for (let t=0; t<T; t++) {
      const raw = emissions[t].map((v,k) => v*(t===0 ? pi[k] :
        sum(f[t-1].map((p,j) => p*transitions[t-1][j][k]))));
      scale[t] = sum(raw);
      f[t] = raw.map(v=>v/scale[t]);
    }
    b[T-1] = [1,1];
    for (let t=T-2; t>=0; t--) {
      b[t] = transitions[t].map(row =>
        sum(row.map((v,k)=>v*emissions[t+1][k]*b[t+1][k]))/scale[t+1]);
    }
    const gamma = f.map((row,t)=>row.map((v,k)=>v*b[t][k]));
    const xi = transitions.map((matrix,t) => matrix.map((row,j) =>
      row.map((v,k)=>f[t][j]*v*emissions[t+1][k]*b[t+1][k]/scale[t+1])));
    return {gamma,xi,ll:sum(scale.map(Math.log))};
  }

  let previous = -Infinity;
  for (let iteration=0; iteration<=200; iteration++) {
    const fit = sequences.map(expectations);
    const objective = sum(fit.map(d=>d.ll)) - lambda*sum(weights.flat().map(v=>v*v))/2;
    if (objective < previous-1e-7) throw Error('目标值下降');
    if ((iteration>2 && objective-previous<1e-7) || iteration===200)
      return {iteration,objective,pi,mu,variance,weights};
    previous = objective;
    pi = [0,1].map(k => sum(fit.map(o=>o.gamma[0][k]))/fit.length);
    for (let k=0; k<2; k++) {
      for (let j=0; j<3; j++) {
        const pairs = [];
        sequences.forEach((seq,i)=>seq.forEach(({x},t)=>{
          if(x[j]!==null) pairs.push([x[j],fit[i].gamma[t][k]]);
        }));
        const mass = sum(pairs.map(pair=>pair[1]));
        mu[k][j] = sum(pairs.map(([x,g])=>x*g))/mass;
        variance[k][j] = Math.max(varianceFloor,
          sum(pairs.map(([x,g])=>g*(x-mu[k][j])**2))/mass);
      }
      const samples = sequences.flatMap((seq,i)=>seq.slice(0,-1).map(({a},t)=>{
        const counts=fit[i].xi[t][k];
        return {u:[1,...a], y:counts[1], n:sum(counts)};
      }));
      const rate = 1/(lambda+0.25*sum(samples.map(({u,n})=>n*dot(u,u))));
      for(let step=0; step<100; step++) {
        const grad=weights[k].map(v=>-lambda*v);
        for(const {u,y,n} of samples) {
          const residual=y-n*sigmoid(dot(weights[k],u));
          u.forEach((v,j)=>grad[j]+=v*residual);
        }
        weights[k]=weights[k].map((v,j)=>v+rate*grad[j]);
      }
    }
  }
}

const csv = readFileSync(process.argv[2] || new URL('../../data/training/p01.csv', import.meta.url), 'utf8').replace(/^\uFEFF/, '');
const data = parseSequences(csv);
const model = train(data);
console.log(JSON.stringify({sequences:data.length, observations:data.flat().length, transitions:data.flat().length-data.length,...model},null,2));
