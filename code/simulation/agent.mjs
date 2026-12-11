// q and predicted probabilities below refer to state 1 in the frozen P01 model.
export function checked(v, length, nullable=false) {
  if (!Array.isArray(v) || v.length!==length || v.some(n =>
    !(nullable && n===null) && !(Number.isFinite(n) && n>=0 && n<=1)))
    throw new Error('Invalid feature vector: '+JSON.stringify(v));
  return v;
}

export function observe(model, q, x) {
  checked(x,3,true);
  const logWeight=model.mu.map((mean,k)=>{
    let value=Math.log(k===1?q:1-q);
    x.forEach((n,i)=>{
      if(n===null) return;
      const variance=model.variance[k][i];
      value-=0.5*(Math.log(2*Math.PI*variance)+(n-mean[i])**2/variance);
    });
    return value;
  });
  return 1/(1+Math.exp(logWeight[0]-logWeight[1]));
}

export function predict(model,q,a) {
  checked(a,4);
  return model.weights.reduce((total,row,k)=>{
    const logit=row[0]+a.reduce((v,n,i)=>v+n*row[i+1],0);
    return total+(k===1?q:1-q)/(1+Math.exp(-logit));
  },0);
}

export function tendency(prompts,prediction) {
  const [lower,upper]=prompts.bands;
  const band=prediction<lower ? 0 : prediction<upper ? 1 : 2;
  return prompts.guide[band]+prompts.suffix;
}

// Signed one-step comparison, computed before the next patient utterance.
export function patientCue(model, prompts, q, actions, mode='state') {
  if (!['state','feedback'].includes(mode)) throw Error('Unknown patient guidance mode');
  const predicted = predict(model,q,actions);
  const reference = predict(model,q,[0,actions[1],0,actions[3]]);
  const delta = predicted-reference;
  let guide = tendency(prompts,predicted);
  let direction = 'none';
  if (mode==='feedback' && Math.abs(delta)>=0.01) {
    direction = delta>0 ? 'up' : 'down';
    guide += delta>0
      ? ' 刚才这句可能让原来的解释听起来多了一点支持。结合你的经历，自己决定是否认同、犹豫，或先谈感受。'
      : ' 刚才这句可能让另一种解释多了一点空间。结合你的经历，自己决定是否认同、犹豫，或先谈感受。';
  }
  return {predicted,reference,delta,guide,direction};
}

export function replay(model,prompts,dialogue,mode=dialogue.mode ?? 'state') {
  let q=observe(model,model.pi[1],dialogue.x1);
  const initial=q;
  const turns=dialogue.rounds.map(({a,x},i)=>{
    const cue=patientCue(model,prompts,q,a,mode);
    q=observe(model,cue.predicted,x);
    return {t:i+1,predicted_z1:cue.predicted,guide:cue.guide,posterior_z1:q};
  });
  return {dialogue_id:dialogue.dialogue_id,initial_z1:initial,turns,final_z1:q};
}

// call receives the role, its system prompt and only its visible history.
export async function simulate({model,prompts,opening,x1,roundCount,id,call,mode='state'}) {
  if(!Number.isInteger(roundCount)||roundCount<1) throw new Error('roundCount must be positive');
  const clean=turns=>turns.map(({speaker,text})=>({speaker,text}));
  const history=[{speaker:'患者',text:opening}];
  const score=async(role,instruction,n,nullable)=>{
    const value=await call(role,instruction,clean(history));
    return checked(typeof value==='string'?JSON.parse(value):value,n,nullable);
  };
  const generate=async(role,instruction)=>{
    const value=await call(role,instruction,clean(history));
    if(typeof value!=='string'||!value.trim()) throw new Error('Empty '+role+' reply');
    return value.trim();
  };
  const first=x1??await score('scorer',prompts.x_scorer,3,true);
  const d={dialogue_id:id,mode,persona_id:prompts.persona_id ?? 'P01',opening,x1:first,rounds:[]};
  let q=observe(model,model.pi[1],first);
  for(let i=0;i<roundCount;i++){
    const c=await generate('counselor',prompts.counselor);
    history.push({speaker:'咨询师',text:c});
    const a=await score('scorer',prompts.a_scorer,4,false);
    const cue=patientCue(model,prompts,q,a,mode);
    const predicted=cue.predicted;
    const p=await generate('patient',prompts.patient+'\n当前内部倾向：'+cue.guide);
    history.push({speaker:'患者',text:p});
    const x=await score('scorer',prompts.x_scorer,3,true);
    d.rounds.push({c,a,p,x,...cue});
    q=observe(model,predicted,x);
  }
  return {dialogue:d,trace:replay(model,prompts,d)};
}

export function blindDialogue(d) {
  const messages=[{speaker:'患者',text:d.opening}];
  for(const r of d.rounds) messages.push({speaker:'咨询师',text:r.c},{speaker:'患者',text:r.p});
  return {dialogue_id:d.dialogue_id,messages};
}
