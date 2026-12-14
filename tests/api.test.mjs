import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import {unlink,readFile} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';

// The server runs on a free port. Prediction history and hard-NEI reviews go to
// temporary files, so the tests never write into the project's own data.
test('HTTP API integration',async t=>{
 const history=path.join(os.tmpdir(),'nei-test-'+randomUUID()+'.json'),reviews=path.join(os.tmpdir(),'nei-test-reviews-'+randomUUID()+'.json');
 const child=spawn(process.execPath,['backend/server.mjs'],{cwd:fileURLToPath(new URL('../',import.meta.url)),env:{...process.env,PORT:'0',NEI_HISTORY_PATH:history,NEI_REVIEWS_PATH:reviews},windowsHide:true});
 let origin;
 try{
  origin=await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('Test server startup timed out.')),12000);child.once('error',reject);child.stdout.on('data',b=>{const match=b.toString().match(/http:\/\/127\.0\.0\.1:\d+/);if(match){clearTimeout(timer);resolve(match[0]);}});child.once('exit',code=>{if(!origin)reject(new Error('Server exited '+code));});});
  const get=p=>fetch(origin+p),post=(p,data,headers={})=>fetch(origin+p,{method:'POST',headers:{'Content-Type':'application/json',...headers},body:JSON.stringify(data)});
  const getJSON=async p=>(await get(p)).json();

  await t.test('Loads the frontend with security headers',async()=>{
   const r=await get('/');assert.equal(r.status,200);
   assert.match(r.headers.get('Content-Security-Policy'),/script-src 'self'/);
   const html=await r.text();assert.match(html,/Research Workbench/);
   for(const page of ['review','evaluation','pipeline'])assert.ok(html.includes(`data-nav="${page}"`));
   for(const p of ['/styles.css','/app.js','/favicon.svg'])assert.equal((await get(p)).status,200);
  });

  await t.test('Reports the trained model and all ten modules',async()=>{
   const h=await getJSON('/api/health');assert.equal(h.model_loaded,true);assert.equal(h.version,'1.0.0');
   const s=await getJSON('/api/summary');
   assert.equal(s.completion_percent,100);assert.equal(s.modules_total,10);assert.equal(s.modules_implemented,10);
   assert.equal(s.pipeline_total,11);assert.equal(typeof s.final_test_scored,'boolean');
   const m=await getJSON('/api/modules');assert.equal(m.modules.length,10);assert.ok(m.modules.every(x=>x.status==='implemented'));
  });

  await t.test('Paginates and filters dataset records',async()=>{
   const d=await getJSON('/api/dataset?label=REFUTE&split=fit');assert.ok(d.total>0);assert.ok(d.items.every(r=>r.label==='REFUTE'&&r.split==='fit'));
   assert.equal((await getJSON('/api/dataset?q=zzzznotfoundzzzz')).total,0);
   assert.equal((await getJSON('/api/dataset?page=-3')).page,1);
  });

  await t.test('Rejects invalid input, invalid JSON, wrong content type and cross-origin requests',async()=>{
   assert.equal((await post('/api/predict',{claim:'short',evidence:'x'})).status,400);
   assert.equal((await fetch(origin+'/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:'{'})).status,400);
   assert.equal((await fetch(origin+'/api/predict',{method:'POST',headers:{'Content-Type':'text/plain'},body:'{}'})).status,415);
   assert.equal((await post('/api/pipeline/run',{},{Origin:'https://untrusted.example'})).status,403);
   assert.equal((await post('/api/hard-nei/reviews',{},{Origin:'https://untrusted.example'})).status,403);
   assert.equal((await post('/api/pipeline/run',{review_policy:'anything'})).status,400);
  });

  await t.test('Examples are held-out validation pairs, never fit or final-test data',async()=>{
   const examples=await getJSON('/api/examples');
   assert.deepEqual(examples.map(e=>e.label),['SUPPORT','REFUTE','NEI']);
   assert.ok(examples.every(e=>e.split==='model-validation'));
  });

  await t.test('Predicts, saves history and exports probabilities',async()=>{
   const ex=(await getJSON('/api/examples')).find(r=>r.label==='NEI');
   const response=await post('/api/predict',ex);assert.equal(response.status,200);
   const p=await response.json(),sum=o=>Object.values(o).reduce((a,b)=>a+b,0);
   assert.ok(['SUPPORT','REFUTE','NEI'].includes(p.label));
   assert.ok(Math.abs(sum(p.probabilities)-1)<1e-10);assert.ok(Math.abs(sum(p.uncalibrated_probabilities)-1)<1e-10);
   const s=await getJSON('/api/summary');
   assert.equal(p.calibrated,s.calibration_fitted);
   if(p.calibrated){
    // Calibrated probabilities are softmax(logits / T) with the temperature saved by P09.
    assert.equal(p.temperature,s.temperature);
    const scaled=p.logits.map(x=>Math.exp(x/p.temperature)),total=scaled.reduce((a,b)=>a+b,0);
    p.class_order.forEach((l,i)=>assert.ok(Math.abs(scaled[i]/total-p.probabilities[l])<1e-12));
   }else assert.deepEqual(p.probabilities,p.uncalibrated_probabilities);
   const h=await getJSON('/api/history');assert.equal(h.items[0].id,p.id);
   const csv=await(await get('/api/history/export')).text();assert.ok(csv.includes(p.id));assert.ok(csv.includes('nei_probability'));
  });

  await t.test('Lists the eleven pipeline stages with their checkpoints',async()=>{
   const d=await getJSON('/api/pipeline');
   assert.deepEqual(d.stages.map(s=>s.id),['P01','P02','P03','P04','P05','P06','P07','P08','P09','P10','P11']);
   assert.ok(d.stages.every(s=>typeof s.status==='string'&&s.name));
   assert.deepEqual(d.policies,['two-reviewer','provisional-unreviewed']);
   assert.equal(d.job.status,'idle');
  });

  await t.test('Records two independent hard-NEI reviews per candidate',async()=>{
   const first=await getJSON('/api/hard-nei?show=all');
   assert.equal(first.available,true);assert.ok(first.summary.candidates>100);assert.equal(first.summary.reviewed_twice,0);
   const [a,b]=first.items,review=(candidate_id,reviewer,decision,note)=>post('/api/hard-nei/reviews',{candidate_id,reviewer,decision,note});
   assert.equal((await review(a.id,'A','insufficient')).status,400);
   assert.equal((await review(a.id,'Reviewer One','maybe')).status,400);
   assert.equal((await review('no-such-candidate','Reviewer One','insufficient')).status,404);
   assert.equal((await review(a.id,'Reviewer One','insufficient','related only')).status,200);
   // The second reviewer does not see the first reviewer's answer.
   const seenByTwo=(await getJSON('/api/hard-nei?show=all&reviewer=Reviewer%20Two')).items.find(c=>c.id===a.id);
   assert.equal(seenByTwo.my_decision,null);assert.equal(seenByTwo.review_count,1);assert.ok(!JSON.stringify(seenByTwo).includes('related only'));
   assert.equal((await review(a.id,'Reviewer Two','sufficient')).status,200);
   assert.equal((await review(a.id,'Reviewer Three','insufficient')).status,409);
   // A reviewer may change their own answer; names are matched without regard to case.
   assert.equal((await review(a.id,'reviewer  two','insufficient')).status,200);
   assert.equal((await review(b.id,'Reviewer One','unrelated')).status,200);
   const mine=await getJSON('/api/hard-nei?show=done&reviewer=Reviewer%20Two');
   assert.equal(mine.total,1);assert.equal(mine.items[0].my_decision,'insufficient');
   const after=await getJSON('/api/hard-nei?show=todo&reviewer=Reviewer%20Three');
   assert.equal(after.summary.reviewed_twice,1);assert.equal(after.summary.reviewed_once,1);
   assert.ok(!after.items.some(c=>c.id===a.id));
   assert.equal((await getJSON('/api/summary')).hard_nei_reviewed,1);
   const saved=JSON.parse(await readFile(reviews,'utf8'));assert.equal(saved.reviews.length,4);
  });

  await t.test('Serves the evaluation, plots and error table when the pipeline has produced them',async()=>{
   const e=await getJSON('/api/evaluation');
   if(!e.available){assert.equal((await get('/api/evaluation/errors')).status,404);return;}
   assert.equal(e.metrics.length,16);assert.equal(typeof e.provisional,'boolean');assert.ok(e.temperature>0);
   assert.ok(e.metrics.every(m=>Number.isFinite(m.value)));
   for(const name of e.plots){const r=await get(`/api/evaluation/plots/${name}.svg`);assert.equal(r.status,200);assert.match(r.headers.get('Content-Type'),/image\/svg\+xml/);assert.ok((await r.text()).startsWith('<svg'));}
   assert.equal((await get('/api/evaluation/plots/unknown.svg')).status,404);
   assert.equal((await get('/api/evaluation/plots/..%2F..%2Fmodel.svg')).status,404);
   const errors=await getJSON('/api/evaluation/errors');assert.equal(errors.rows.length,errors.errors);
  });

  await t.test('Reports reproduction, recovery and the research package',async()=>{
   const r=await getJSON('/api/release');
   for(const key of ['reproduction','recovery','scan','manifest','resource_trial'])assert.ok(key in r);
   if(r.reproduction){assert.equal(r.reproduction.expected_values,16);assert.equal(r.reproduction.retrained,false);}
   const pack=await get('/api/release/package');
   if(r.manifest){assert.equal(pack.status,200);const bytes=new Uint8Array(await pack.arrayBuffer());assert.equal(String.fromCharCode(bytes[0],bytes[1]),'PK');}
   else assert.equal(pack.status,404);
  });

  await t.test('Provides the split manifest and explicit not-found errors',async()=>{
   assert.ok((await getJSON('/api/manifest')).length>1000);
   assert.equal((await get('/api/unknown')).status,404);assert.equal((await get('/not-a-page')).status,404);
   assert.equal((await get('/api/training/status')).status,404);
   assert.equal((await fetch(origin+'/',{method:'DELETE'})).status,405);
  });
 }finally{child.kill();await new Promise(resolve=>{if(child.exitCode!==null)resolve();else child.once('exit',resolve);});await unlink(history).catch(()=>{});await unlink(reviews).catch(()=>{});}
});
