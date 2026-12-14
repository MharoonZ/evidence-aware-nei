import test from 'node:test';
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import os from 'node:os';
import path from 'node:path';
import {unlink} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';

test('HTTP API integration',async t=>{
 const history=path.join(os.tmpdir(),'nei-test-'+randomUUID()+'.json');
 const child=spawn(process.execPath,['backend/server.mjs'],{cwd:fileURLToPath(new URL('../../../../',import.meta.url)),env:{...process.env,PORT:'0',NEI_HISTORY_PATH:history},windowsHide:true});
 let origin;
 try{
  origin=await new Promise((resolve,reject)=>{const timer=setTimeout(()=>reject(new Error('Test server startup timed out.')),12000);child.once('error',reject);child.stdout.on('data',b=>{const match=b.toString().match(/http:\/\/127\.0\.0\.1:\d+/);if(match){clearTimeout(timer);resolve(match[0]);}});child.once('exit',code=>{if(!origin)reject(new Error('Server exited '+code));});});
  const get=p=>fetch(origin+p),post=(p,data,headers={})=>fetch(origin+p,{method:'POST',headers:{'Content-Type':'application/json',...headers},body:JSON.stringify(data)});
  await t.test('Loads the live frontend and security headers',async()=>{const r=await get('/');assert.equal(r.status,200);assert.match(r.headers.get('Content-Security-Policy'),/script-src 'self'/);assert.match(await r.text(),/Research Workbench/);for(const p of ['/styles.css','/app.js','/favicon.svg'])assert.equal((await get(p)).status,200);});
  await t.test('Reports a real trained model and honest 40% scope',async()=>{const h=await(await get('/api/health')).json();assert.equal(h.model_loaded,true);const s=await(await get('/api/summary')).json();assert.equal(s.completion_percent,40);assert.equal(s.modules_total,10);assert.equal(s.modules_implemented,4);assert.equal(s.final_test_scored,false);});
  await t.test('Paginates and filters actual dataset records',async()=>{const d=await(await get('/api/dataset?label=REFUTE&split=fit')).json();assert.ok(d.total>0);assert.ok(d.items.every(r=>r.label==='REFUTE'&&r.split==='fit'));const empty=await(await get('/api/dataset?q=zzzznotfoundzzzz')).json();assert.equal(empty.total,0);});
  await t.test('Rejects invalid input, invalid JSON and cross-origin training requests',async()=>{assert.equal((await post('/api/predict',{claim:'short',evidence:'x'})).status,400);const malformed=await fetch(origin+'/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:'{'});assert.equal(malformed.status,400);assert.equal((await post('/api/training',{}, {Origin:'https://untrusted.example'})).status,403);});
  await t.test('Infers, persists history and exports actual probability scores',async()=>{const examples=await(await get('/api/examples')).json();const ex=examples.find(r=>r.label==='NEI');const response=await post('/api/predict',ex);assert.equal(response.status,200);const p=await response.json();assert.ok(['SUPPORT','REFUTE','NEI'].includes(p.label));assert.equal(p.calibrated,false);assert.ok(Math.abs(Object.values(p.probabilities).reduce((a,b)=>a+b,0)-1)<1e-10);const h=await(await get('/api/history')).json();assert.equal(h.items[0].id,p.id);const csv=await(await get('/api/history/export')).text();assert.ok(csv.includes(p.id));assert.ok(csv.includes('nei_probability'));});
  await t.test('Provides grouped manifest and explicit not-found errors',async()=>{const m=await(await get('/api/manifest')).json();assert.ok(m.length>1000);assert.equal((await get('/api/unknown')).status,404);assert.equal((await get('/not-a-page')).status,404);});
 }finally{child.kill();await new Promise(resolve=>{if(child.exitCode!==null)resolve();else child.once('exit',resolve);});await unlink(history).catch(()=>{});}
});
