// Portable inference for the exact TF-IDF/linear feature layout of pipeline stage P07.
const STOP = new Set('the a an of to and in is are was were for with by on as at from that this it be has have can may we our these those than or which'.split(' '));
const NEG = new Set(['not','no','without','never','lack','lacks','neither']);
const words = s => new Set((s.toLowerCase().match(/[a-z0-9]{2,}/g)||[]).filter(t=>!STOP.has(t)));
function intersect(a,b) {return [...a].filter(x=>b.has(x)).length;}
export function auxiliary(claim,evidence) {
  const c=words(claim),e=words(evidence), i=intersect(c,e);
  const cn=new Set(claim.match(/\d+(?:\.\d+)?/g)||[]),en=new Set(evidence.match(/\d+(?:\.\d+)?/g)||[]);
  const nc=[...c].some(x=>NEG.has(x)),ne=[...e].some(x=>NEG.has(x));
  return [i/Math.max(c.size+e.size-i,1),i/Math.max(c.size,1),+nc,+ne,+(nc!==ne),intersect(cn,en)/Math.max(cn.size,1)];
}
export function vectorize(text,model) {
  const counts=new Map();
  // Match Python's ASCII word-token boundary behavior, including underscores.
  for(const match of text.toLowerCase().matchAll(/(?<![\p{L}\p{N}_])[a-z0-9]{2,}(?![\p{L}\p{N}_])/gu)) {
    const id=model.vocabulary[match[0]];
    if(id!==undefined) counts.set(id,(counts.get(id)||0)+1);
  }
  let norm=0;
  for(const [id,n] of counts){const v=(1+Math.log(n))*model.idf[id]; counts.set(id,v);norm+=v*v;}
  norm=Math.sqrt(norm)||1;
  for(const [id,n] of counts) counts.set(id,n/norm);
  return counts;
}
const softmax=(logits,t=1)=>{const scaled=logits.map(x=>x/t),max=Math.max(...scaled),exp=scaled.map(x=>Math.exp(x-max)),sum=exp.reduce((a,b)=>a+b,0);return exp.map(x=>x/sum);};
// temperature: the value fitted in P09. When given, the reported probabilities are calibrated.
export function predict(model,claim,evidence,temperature=null) {
  const started=performance.now(),c=vectorize(claim,model),e=vectorize(evidence,model),n=model.idf.length;
  const logits=[...model.intercept], ids=new Set([...c.keys(),...e.keys()]);
  for(const i of ids){
    const a=c.get(i)||0,b=e.get(i)||0;
    for(let k=0;k<3;k++){const w=model.coefficients[k];logits[k]+=w[i]*a+w[n+i]*b+w[2*n+i]*Math.abs(a-b)+w[3*n+i]*a*b;}
  }
  const extra=auxiliary(claim,evidence);
  for(let k=0;k<3;k++)for(let j=0;j<extra.length;j++)logits[k]+=model.coefficients[k][4*n+j]*extra[j];
  const raw=softmax(logits),calibrated=temperature>0,probabilities=calibrated?softmax(logits,temperature):raw;
  const best=probabilities.indexOf(Math.max(...probabilities)),named=p=>Object.fromEntries(model.labels.map((l,i)=>[l,p[i]]));
  return {label:model.labels[best],confidence:probabilities[best],probabilities:named(probabilities),uncalibrated_probabilities:named(raw),
    logits, class_order:model.labels, model:model.model_name, calibrated,temperature:calibrated?temperature:null,latency_ms:Math.round((performance.now()-started)*100)/100,
    lexical_overlap:extra[0],coverage:(c.size+e.size)/Math.max((claim+' '+evidence).toLowerCase().match(/\b[a-z0-9]{2,}\b/g)?.length||1,1),
    note:(calibrated?'Lexical baseline with temperature scaling.':'Uncalibrated lexical baseline.')+' This prediction is not an expert scientific assessment.'};
}
