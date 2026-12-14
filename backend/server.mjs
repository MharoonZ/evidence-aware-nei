import http from 'node:http';
import {readFile,writeFile,rename,mkdir} from 'node:fs/promises';
import {fileURLToPath} from 'node:url';
import path from 'node:path';
import {spawn} from 'node:child_process';
import {randomUUID} from 'node:crypto';
import {predict} from './inference.mjs';
import {modules,stages} from './modules.mjs';

const VERSION='1.0.0';
const ROOT=fileURLToPath(new URL('../',import.meta.url));
// Data and artifacts normally live in the project folder. NEI_ROOT points both the
// backend and the Python pipeline at another workspace.
const DATA_ROOT=process.env.NEI_ROOT?path.resolve(process.env.NEI_ROOT):ROOT;
const file=p=>path.join(DATA_ROOT,p);
const readJSON=async p=>JSON.parse(await readFile(file(p),'utf8'));
const optional=async p=>{try{return await readJSON(p);}catch{return null;}};
async function saveJSON(target,value){await mkdir(path.dirname(target),{recursive:true});const temp=target+'.tmp';await writeFile(temp,JSON.stringify(value));await rename(temp,target);}

let model,summary,pairs,temperature;
async function loadArtifacts(){
 model=await readJSON('artifacts/model.json');summary=await readJSON('artifacts/training-summary.json');pairs=await readJSON('data/pairs.json');
 temperature=(await optional('artifacts/calibration/temperature.json'))?.temperature??null;
}
await loadArtifacts();

const historyPath=process.env.NEI_HISTORY_PATH||file('artifacts/workbench-history.json');
let history=[];
try{history=JSON.parse(await readFile(historyPath,'utf8'));}catch{}
let writing=Promise.resolve();
function persist(){writing=writing.catch(()=>{}).then(()=>saveJSON(historyPath,history));return writing;}

// Hard NEI reviews: every decision a reviewer records, newest last.
const reviewsPath=process.env.NEI_REVIEWS_PATH||file('data/hard/reviews.json');
const DECISIONS=['insufficient','sufficient','unrelated'];
const REVIEWERS_PER_CANDIDATE=2;
let reviewLog=[];
try{reviewLog=JSON.parse(await readFile(reviewsPath,'utf8')).reviews||[];}catch{}
let reviewWriting=Promise.resolve();
function persistReviews(){reviewWriting=reviewWriting.catch(()=>{}).then(()=>saveJSON(reviewsPath,{schema_version:1,reviews:reviewLog}));return reviewWriting;}
const reviewerKey=name=>String(name||'').trim().replace(/\s+/g,' ').toLowerCase();
// candidate id -> Map(reviewer key -> latest review)
function latestReviews(){const by=new Map();for(const r of reviewLog){if(!by.has(r.candidate_id))by.set(r.candidate_id,new Map());by.get(r.candidate_id).set(reviewerKey(r.reviewer),r);}return by;}

const POLICIES=['two-reviewer','provisional-unreviewed'];
let job={status:'idle',message:'No pipeline run has been started from the app.',log:''};
async function pipelineState(){
 const saved=await optional('artifacts/pipeline/checkpoints.json'),config=await optional('artifacts/pipeline/run-config.json');
 const rows=stages.map(s=>{const c=saved?.stages?.[s.id]||{};return {...s,status:c.status||'NOT_RUN',completed_at:c.completed_at||null,seconds:c.seconds??null,message:c.message||null,executions:c.executions||0,outputs:c.outputs||[]};});
 return {stages:rows,completed:rows.filter(r=>r.status==='COMPLETED').length,total:rows.length,review_policy:config?.review?.policy||null,run_id:config?.run_id||saved?.run_id||null};
}
async function executionLog(limit){try{const lines=(await readFile(file('artifacts/pipeline/execution-log.jsonl'),'utf8')).trim().split('\n');return lines.slice(-limit).map(l=>JSON.parse(l)).reverse();}catch{return [];}}

// Keep the whole SciFact corpus parsed in memory so that documents can be looked up quickly.
let corpusCache=[];
try{corpusCache=(await readFile(file('data/raw/corpus.jsonl'),'utf8')).split('\n').filter(Boolean).map(l=>JSON.parse(l));}catch{}
const port=Number(process.env.PORT||4173);
const json=(res,code,value)=>{res.writeHead(code,{'Content-Type':'application/json; charset=utf-8','Cache-Control':'no-store'});res.end(JSON.stringify(value));};
const fail=(status,message)=>{const e=new Error(message);e.status=status;return e;};
// 23,000 characters (claim + evidence limits) can take up to 6 bytes each in JSON, so the byte limit is set above that.
const BODY_LIMIT=160000;
async function body(req,res){let chunks=[],size=0;
 // An oversized body is read to its end without being kept, so the client receives the 413 instead of a dropped connection.
 for await(const chunk of req){size+=chunk.length;if(size>BODY_LIMIT){chunks=null;if(size>4*BODY_LIMIT)break;}else chunks?.push(chunk);}
 // Reading may have stopped early, so the client is told not to reuse this connection.
 if(!chunks){res.setHeader('Connection','close');throw fail(413,'Request exceeds 160 KB.');}
 try{const value=JSON.parse(Buffer.concat(chunks).toString());if(value===null||typeof value!=='object')throw 0;return value;}catch{throw fail(400,'Send a valid JSON request body.');}}
function csv(rows){const cell=s=>{let value=String(s??'');if(/^[=+\-@\t\r]/.test(value))value="'"+value;return '"'+value.replaceAll('"','""')+'"';};return rows.map(r=>r.map(cell).join(',')).join('\r\n');}
function cleanFilter(url){return {q:(url.searchParams.get('q')||'').toLowerCase().slice(0,200),label:url.searchParams.get('label')||'',split:url.searchParams.get('split')||''};}
const pageOf=url=>{const n=Math.floor(Number(url.searchParams.get('page')));return Number.isFinite(n)&&n>=1?Math.min(n,1e9):1;};
const PLOTS=['reliability','confidence-histogram','metric-comparison'];
// Every API route and the one method it accepts; any other method on these paths is answered with 405.
const API_METHODS={...Object.fromEntries(['health','summary','modules','dataset','examples','history','history/export','manifest','pipeline','hard-nei','evaluation','evaluation/errors','release','release/package'].map(r=>['/api/'+r,'GET'])),
 '/api/predict':'POST','/api/pipeline/run':'POST','/api/hard-nei/reviews':'POST'};

const server=http.createServer(async(req,res)=>{
 try{
  res.setHeader('X-Content-Type-Options','nosniff');
  res.setHeader('Referrer-Policy','same-origin');
  res.setHeader('Content-Security-Policy',"default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'self'");
  const url=new URL(req.url,'http://localhost'),p=url.pathname;
  if(p.startsWith('/api/')&&req.method==='POST'){
   const origin=req.headers.origin;
   if(origin&&origin!==`http://${req.headers.host}`)return json(res,403,{error:'Cross-origin requests are not allowed.'});
   if(!(req.headers['content-type']||'').startsWith('application/json'))return json(res,415,{error:'Use application/json.'});
  }
  if(p==='/api/health'&&req.method==='GET')return json(res,200,{status:'ok',model_loaded:true,version:VERSION});
  if(p==='/api/summary'&&req.method==='GET'){
   const state=await pipelineState(),done=id=>state.stages.find(s=>s.id===id).status==='COMPLETED';
   const adjudicated=await optional('data/hard/adjudicated.json'),candidates=await optional('data/hard/candidates.json')||[];
   const latest=latestReviews();
   return json(res,200,{...summary,modules_total:modules.length,modules_implemented:modules.filter(m=>m.status==='implemented').length,
    completion_percent:Math.round(modules.filter(m=>m.status==='implemented').length/modules.length*100),history_count:history.length,
    pipeline_completed:state.completed,pipeline_total:state.total,review_policy:state.review_policy,
    final_test_scored:done('P08'),calibration_fitted:done('P09')&&temperature!==null,temperature,evaluation_available:done('P10'),
    hard_nei_candidates:candidates.length,hard_nei_reviewed:candidates.filter(c=>(latest.get(c.id)?.size||0)>=REVIEWERS_PER_CANDIDATE).length,
    hard_nei_accepted:adjudicated?.accepted??0,provisional:adjudicated?adjudicated.provisional:null});
  }
  if(p==='/api/modules'&&req.method==='GET'){const implemented=modules.filter(m=>m.status==='implemented').length;return json(res,200,{total:modules.length,implemented,percent:Math.round(implemented/modules.length*100),modules});}
  if(p==='/api/dataset'&&req.method==='GET'){
   const {q,label,split}=cleanFilter(url),page=pageOf(url),limit=12;
   const filtered=pairs.filter(r=>(!q||(r.claim+' '+r.evidence+' '+r.claim_id).toLowerCase().includes(q))&&(!label||r.label===label)&&(!split||r.split===split));
   return json(res,200,{items:filtered.slice((page-1)*limit,page*limit),total:filtered.length,page,pages:Math.ceil(filtered.length/limit)});
  }
  if(p==='/api/examples'&&req.method==='GET'){
   // Examples come from model-validation data: pairs the model was not fitted on.
   // Final-test pairs are never offered here.
   return json(res,200,model.labels.map(label=>pairs.find(r=>r.split==='model-validation'&&r.label===label)));
  }
  if(p==='/api/predict'&&req.method==='POST'){
   const input=await body(req,res),claim=typeof input.claim==='string'?input.claim.trim():'',evidence=typeof input.evidence==='string'?input.evidence.trim():'';
   if(claim.length<10||claim.length>3000||evidence.length<20||evidence.length>20000)return json(res,400,{error:'Use a claim of 10–3,000 characters and evidence of 20–20,000 characters.'});
   const prediction={id:randomUUID(),created_at:new Date().toISOString(),claim,evidence,...predict(model,claim,evidence,temperature)};
   history.unshift(prediction);history=history.slice(0,500);await persist();return json(res,200,prediction);
  }
  if(p==='/api/history'&&req.method==='GET')return json(res,200,{items:history});
  if(p==='/api/history/export'&&req.method==='GET'){
   res.writeHead(200,{'Content-Type':'text/csv; charset=utf-8','Content-Disposition':'attachment; filename="nei-workbench-predictions.csv"'});
   return res.end(csv([['id','created_at','claim','evidence','label','support_probability','refute_probability','nei_probability','calibrated','temperature','model'],...history.map(r=>[r.id,r.created_at,r.claim,r.evidence,r.label,r.probabilities.SUPPORT,r.probabilities.REFUTE,r.probabilities.NEI,Boolean(r.calibrated),r.temperature??'',r.model])]));
  }
  if(p==='/api/manifest'&&req.method==='GET')return json(res,200,await readJSON('data/split-manifest.json'));

  // Batch pipeline (P01 to P11)
  if(p==='/api/pipeline'&&req.method==='GET')return json(res,200,{...await pipelineState(),job,log:await executionLog(40),policies:POLICIES});
  if(p==='/api/pipeline/run'&&req.method==='POST'){
   const input=await body(req,res),policy=input.review_policy||'two-reviewer';
   if(!POLICIES.includes(policy))return json(res,400,{error:'Unknown review policy.'});
   if(job.status==='running')return json(res,409,{error:'A pipeline run is already in progress.'});
   await reviewWriting;
   // Each run owns one record. Its events may only change that record, and only once,
   // so a late event of an earlier run can never overwrite the state of a newer run.
   const run={status:'running',started_at:new Date().toISOString(),review_policy:policy,message:'Running the pipeline. Completed stages with valid checkpoints are skipped.',log:''};
   job=run;let settled=false;
   const settle=(status,message)=>{if(settled)return;settled=true;run.status=status;run.message=message;};
   const child=spawn(process.env.NEI_PYTHON||'python',['-m','pipeline','run','--review-policy',policy],{cwd:ROOT,windowsHide:true,env:{...process.env,PYTHONIOENCODING:'utf-8'}});
   const collect=b=>{run.log=(run.log+b.toString()).slice(-12000);};
   child.stdout.on('data',collect);child.stderr.on('data',collect);
   child.on('error',e=>settle('failed','Python could not be started: '+e.message));
   child.on('close',async code=>{
    if(settled)return;
    try{await loadArtifacts();}catch(e){settle('failed',e.message);return;}
    const state=await pipelineState(),waiting=state.stages.find(s=>s.status==='WAITING');
    if(code!==0)settle('failed','A stage failed. Completed stages keep their checkpoints; fix the cause and run again.');
    else if(waiting)settle('waiting',`${waiting.id} is waiting: ${waiting.message}`);
    else settle('completed',`${state.completed} of ${state.total} stages are complete.`);
   });
   return json(res,202,{status:'running'});
  }

  // Hard NEI review (P04 candidates, P05 decisions)
  if(p==='/api/hard-nei'&&req.method==='GET'){
   const candidates=await optional('data/hard/candidates.json');
   if(!candidates)return json(res,200,{available:false,items:[],total:0,page:1,pages:0});
   const me=reviewerKey(url.searchParams.get('reviewer')).slice(0,40),show=url.searchParams.get('show')||'todo',latest=latestReviews();
   const rows=candidates.map(c=>{const given=latest.get(c.id)||new Map(),mine=me?given.get(me):undefined;
    return {...c,review_count:given.size,my_decision:mine?.decision||null,my_note:mine?.note||'',closed:!mine&&given.size>=REVIEWERS_PER_CANDIDATE};});
   const filtered=rows.filter(r=>show==='all'||(show==='done'?r.my_decision:!r.my_decision&&!r.closed));
   const page=pageOf(url),limit=6,names=new Map();
   for(const given of latest.values())for(const r of given.values()){const k=reviewerKey(r.reviewer);names.set(k,{name:r.reviewer,count:(names.get(k)?.count||0)+1});}
   const adjudicated=await optional('data/hard/adjudicated.json');
   return json(res,200,{available:true,decisions:DECISIONS,reviewers_per_candidate:REVIEWERS_PER_CANDIDATE,
    summary:{candidates:rows.length,reviewed_once:rows.filter(r=>r.review_count===1).length,reviewed_twice:rows.filter(r=>r.review_count>=REVIEWERS_PER_CANDIDATE).length,
     reviewers:[...names.values()],adjudicated:adjudicated&&{policy:adjudicated.policy,provisional:adjudicated.provisional,accepted:adjudicated.accepted,rejected:adjudicated.rejected,agreement:adjudicated.agreement}},
    items:filtered.slice((page-1)*limit,page*limit),total:filtered.length,page,pages:Math.ceil(filtered.length/limit)});
  }
  if(p==='/api/hard-nei/reviews'&&req.method==='POST'){
   const input=await body(req,res),reviewer=String(input.reviewer||'').trim().replace(/\s+/g,' '),note=typeof input.note==='string'?input.note.trim().slice(0,500):'';
   if(reviewer.length<2||reviewer.length>40)return json(res,400,{error:'Enter a reviewer name of 2–40 characters.'});
   if(!DECISIONS.includes(input.decision))return json(res,400,{error:'Choose insufficient, sufficient or unrelated.'});
   const candidates=await optional('data/hard/candidates.json')||[];
   if(!candidates.some(c=>c.id===input.candidate_id))return json(res,404,{error:'Unknown hard NEI candidate.'});
   const given=latestReviews().get(input.candidate_id)||new Map();
   if(!given.has(reviewerKey(reviewer))&&given.size>=REVIEWERS_PER_CANDIDATE)return json(res,409,{error:'Two other reviewers have already reviewed this candidate.'});
   const review={candidate_id:input.candidate_id,reviewer,decision:input.decision,note,at:new Date().toISOString()};
   reviewLog.push(review);await persistReviews();
   return json(res,200,{saved:true,review_count:given.has(reviewerKey(reviewer))?given.size:given.size+1});
  }

  // Evaluation (P08 to P10)
  if(p==='/api/evaluation'&&req.method==='GET'){
   const metrics=await optional('artifacts/evaluation/metrics.json');
   if(!metrics)return json(res,200,{available:false});
   const state=await pipelineState();
   return json(res,200,{available:true,current:state.stages.find(s=>s.id==='P10').status==='COMPLETED',...metrics,
    calibration:await optional('artifacts/calibration/temperature.json'),throughput:await optional('artifacts/scores/throughput.json'),
    freeze:await optional('data/frozen/freeze-report.json'),plots:PLOTS});
  }
  if(p==='/api/evaluation/errors'&&req.method==='GET'){const errors=await optional('artifacts/evaluation/hard-nei-errors.json');return errors?json(res,200,errors):json(res,404,{error:'The evaluation has not been run yet.'});}
  const plot=p.match(/^\/api\/evaluation\/plots\/([a-z-]+)\.svg$/);
  if(plot&&req.method==='GET'){
   if(!PLOTS.includes(plot[1]))return json(res,404,{error:'Unknown plot.'});
   try{const svg=await readFile(file(`artifacts/evaluation/plots/${plot[1]}.svg`));res.writeHead(200,{'Content-Type':'image/svg+xml; charset=utf-8','Cache-Control':'no-store'});return res.end(svg);}
   catch{return json(res,404,{error:'The evaluation has not been run yet.'});}
  }

  // Reproduction, recovery and research package (P11)
  if(p==='/api/release'&&req.method==='GET'){
   const state=await pipelineState();
   return json(res,200,{current:state.stages.find(s=>s.id==='P11').status==='COMPLETED',reproduction:await optional('artifacts/release/reproduction-report.json'),
    recovery:await optional('artifacts/release/recovery-report.json'),scan:await optional('artifacts/release/package-scan.json'),
    manifest:await optional('artifacts/release/release-manifest.json'),resource_trial:await optional('artifacts/pipeline/deberta-resource-trial.json')});
  }
  if(p==='/api/release/package'&&req.method==='GET'){
   try{const zip=await readFile(file('artifacts/release/research-package.zip'));res.writeHead(200,{'Content-Type':'application/zip','Content-Disposition':'attachment; filename="evidence-aware-nei-research-package.zip"','Content-Length':zip.length});return res.end(zip);}
   catch{return json(res,404,{error:'The research package has not been built yet.'});}
  }

  if(p.startsWith('/api/')){
   const allowed=API_METHODS[p]||(plot?'GET':null);
   if(allowed){res.setHeader('Allow',allowed);return json(res,405,{error:`Method not allowed. Use ${allowed}.`});}
   return json(res,404,{error:'API route not found.'});
  }
  if(req.method!=='GET'&&req.method!=='HEAD')return json(res,405,{error:'Method not allowed.'});
  const files={'/':'index.html','/index.html':'index.html','/styles.css':'styles.css','/app.js':'app.js','/favicon.svg':'favicon.svg'};
  if(!files[p])return json(res,404,{error:'Page not found.'});
  const ext=path.extname(files[p]),mime={'.html':'text/html','.css':'text/css','.js':'text/javascript','.svg':'image/svg+xml'};
  const content=await readFile(path.join(ROOT,'frontend',files[p]));
  res.writeHead(200,{'Content-Type':mime[ext]+'; charset=utf-8','Cache-Control':'no-cache'});res.end(req.method==='HEAD'?undefined:content);
 }catch(e){if(!e.status)console.error(e.message);return json(res,e.status||500,{error:e.status?e.message:'Unable to complete this request.'});}
});
server.requestTimeout=30000;
// HOST stays on the loopback address unless it is set, for example to 0.0.0.0 inside a container.
const host=process.env.HOST||'127.0.0.1';
server.listen(port,host,()=>console.log(`Evidence Aware NEI: http://${host}:${server.address().port}`));
