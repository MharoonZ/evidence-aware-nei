import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {predict} from '../backend/inference.mjs';
import {modules,stages} from '../backend/modules.mjs';
const read=p=>JSON.parse(readFileSync(new URL('../'+p,import.meta.url),'utf8'));
const model=read('artifacts/model.json'),pairs=read('data/pairs.json'),manifest=read('data/split-manifest.json'),saved=read('artifacts/validation-predictions.json');

test('Portable Node inference matches Python probabilities for every saved validation pair',()=>{
 const byId=new Map(pairs.map(r=>[r.id,r]));let maxDelta=0;
 for(const expected of saved){const row=byId.get(expected.id),actual=predict(model,row.claim,row.evidence);
  for(let k=0;k<3;k++){const delta=Math.abs(actual.probabilities[model.labels[k]]-expected.probabilities[k]);maxDelta=Math.max(maxDelta,delta);assert.ok(delta<1e-8,`${row.id} ${model.labels[k]} probability delta ${delta}`);}
  assert.equal(actual.label,expected.prediction);
 }
 console.log(`Python/Node parity: ${saved.length} pairs; max probability difference ${maxDelta}`);
});
test('Every claim and citation-connected group occurs in exactly one split',()=>{
 const claims=new Map(),groups=new Map();
 for(const row of manifest){assert.ok(!claims.has(row.claim_id));claims.set(row.claim_id,row.split);if(groups.has(row.group_id))assert.equal(groups.get(row.group_id),row.split);else groups.set(row.group_id,row.split);}
 for(const row of pairs)assert.equal(claims.get(row.claim_id),row.split);
});
test('Easy NEI excludes all known evidence and cited papers; IDs and labels are preserved',()=>{
 const raw=[...readFileSync(new URL('../data/raw/claims_train.jsonl',import.meta.url),'utf8').trim().split('\n'),...readFileSync(new URL('../data/raw/claims_dev.jsonl',import.meta.url),'utf8').trim().split('\n')].map(JSON.parse);
 const claims=new Map(raw.map(r=>[String(r.id),r]));assert.equal(new Set(pairs.map(r=>r.id)).size,pairs.length);
 for(const row of pairs){const original=claims.get(row.claim_id);assert.equal(row.claim,original.claim);assert.ok(model.labels.includes(row.label));if(row.construction==='easy-unrelated'){assert.equal(row.label,'NEI');assert.ok(!original.cited_doc_ids.map(String).includes(row.evidence_id));assert.ok(!Object.hasOwn(original.evidence,row.evidence_id));}}
});
test('Validation scores cover only model-validation pairs and all probabilities are valid',()=>{
 const byId=new Map(pairs.map(r=>[r.id,r]));for(const row of saved){assert.equal(byId.get(row.id).split,'model-validation');assert.ok(row.probabilities.every(p=>Number.isFinite(p)&&p>=0&&p<=1));assert.ok(Math.abs(row.probabilities.reduce((a,b)=>a+b,0)-1)<1e-10);}
 // The model file is written by training (P07) and never carries a temperature; P09 saves it separately.
 assert.equal(model.temperature,null);
});
test('All ten modules are implemented and every pipeline stage belongs to one',()=>{
 assert.equal(modules.length,10);assert.ok(modules.every(m=>m.status==='implemented'));
 assert.deepEqual(stages.map(s=>s.id),['P01','P02','P03','P04','P05','P06','P07','P08','P09','P10','P11']);
});
test('Temperature scaling keeps the predicted label and softens confidence when T > 1',()=>{
 const row=pairs.find(r=>r.split==='model-validation'),raw=predict(model,row.claim,row.evidence),scaled=predict(model,row.claim,row.evidence,2);
 assert.equal(raw.calibrated,false);assert.equal(scaled.calibrated,true);assert.equal(scaled.temperature,2);
 assert.equal(scaled.label,raw.label);assert.ok(scaled.confidence<raw.confidence);
 assert.deepEqual(scaled.uncalibrated_probabilities,raw.probabilities);
 assert.ok(Math.abs(Object.values(scaled.probabilities).reduce((a,b)=>a+b,0)-1)<1e-10);
});
test('Saved final-test scores reproduce the reported metrics in Node',()=>{
 // Independent check of the Python evaluator: recompute NEI-F1 and the Brier score in JavaScript.
 let metrics,scores,temperature;
 try{metrics=read('artifacts/evaluation/metrics.json');scores={easy:read('artifacts/scores/easy-test.json'),hard:read('artifacts/scores/hard-test.json')};temperature=read('artifacts/calibration/temperature.json').temperature;}
 catch{console.log('Evaluation artifacts are not present; run the pipeline to enable this check.');return;}
 const softmax=(l,t)=>{const s=l.map(x=>x/t),m=Math.max(...s),e=s.map(x=>Math.exp(x-m)),sum=e.reduce((a,b)=>a+b,0);return e.map(x=>x/sum);};
 for(const test of ['easy','hard'])for(const [state,t] of [['uncalibrated',1],['calibrated',temperature]]){
  let tp=0,fp=0,fn=0,brier=0;const rows=scores[test].rows,order=scores[test].class_order;
  for(const r of rows){const p=softmax(r.logits,t),y=order.indexOf(r.label),guess=p.indexOf(Math.max(...p));
   if(guess===2&&y===2)tp++;else if(guess===2)fp++;else if(y===2)fn++;
   brier+=p.reduce((a,v,k)=>a+(v-(k===y?1:0))**2,0);}
  const value=name=>metrics.metrics.find(m=>m.test===test&&m.calibration===state&&m.metric===name).value;
  assert.ok(Math.abs(2*tp/(2*tp+fp+fn||1)-value('nei_f1'))<1e-9,`${test}/${state} NEI-F1`);
  assert.ok(Math.abs(brier/rows.length-value('brier'))<1e-9,`${test}/${state} Brier`);
 }
});
test('Portable inference handles unseen words and Unicode without invalid probabilities',()=>{for(const texts of [['zzzzzz oooooo','xxxxxxxx aaaaaa'],['β-cell activity μg/ml','αIIβ3 expression and naïve cells'],['No evidence supports 10% growth.','Growth was not observed at 20%.']]){const p=predict(model,...texts);assert.ok(Object.values(p.probabilities).every(Number.isFinite));assert.ok(Math.abs(Object.values(p.probabilities).reduce((a,b)=>a+b,0)-1)<1e-10);}});
