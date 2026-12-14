import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {predict} from '../../../../backend/inference.mjs';
import {modules} from '../../../../backend/modules.mjs';
const read=p=>JSON.parse(readFileSync(new URL('../../../../'+p,import.meta.url),'utf8'));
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
 const raw=[...readFileSync(new URL('../../../../data/raw/claims_train.jsonl',import.meta.url),'utf8').trim().split('\n'),...readFileSync(new URL('../../../../data/raw/claims_dev.jsonl',import.meta.url),'utf8').trim().split('\n')].map(JSON.parse);
 const claims=new Map(raw.map(r=>[String(r.id),r]));assert.equal(new Set(pairs.map(r=>r.id)).size,pairs.length);
 for(const row of pairs){const original=claims.get(row.claim_id);assert.equal(row.claim,original.claim);assert.ok(model.labels.includes(row.label));if(row.construction==='easy-unrelated'){assert.equal(row.label,'NEI');assert.ok(!original.cited_doc_ids.map(String).includes(row.evidence_id));assert.ok(!Object.hasOwn(original.evidence,row.evidence_id));}}
});
test('Final-test/calibration data remain unscored and all probabilities are valid',()=>{
 const byId=new Map(pairs.map(r=>[r.id,r]));for(const row of saved){assert.equal(byId.get(row.id).split,'model-validation');assert.ok(row.probabilities.every(p=>Number.isFinite(p)&&p>=0&&p<=1));assert.ok(Math.abs(row.probabilities.reduce((a,b)=>a+b,0)-1)<1e-10);}
 assert.equal(read('artifacts/training-summary.json').final_test_scored,false);assert.equal(model.temperature,null);
});
test('40% scope is exactly four implemented modules out of ten',()=>{assert.equal(modules.length,10);assert.equal(modules.filter(m=>m.status==='implemented').length,4);});
test('Portable inference handles unseen words and Unicode without invalid probabilities',()=>{for(const texts of [['zzzzzz oooooo','xxxxxxxx aaaaaa'],['β-cell activity μg/ml','αIIβ3 expression and naïve cells'],['No evidence supports 10% growth.','Growth was not observed at 20%.']]){const p=predict(model,...texts);assert.ok(Object.values(p.probabilities).every(Number.isFinite));assert.ok(Math.abs(Object.values(p.probabilities).reduce((a,b)=>a+b,0)-1)<1e-10);}});
