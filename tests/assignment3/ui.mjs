// Black-box and regression tests of the browser interface.
// A real browser (Microsoft Edge or Chrome, headless) is driven through the DevTools
// protocol: the script clicks, types and reads the page as a user would, saves a
// screenshot after each case, and records which parts of frontend/app.js were executed.
//
//   node tests/assignment3/ui.mjs
import {spawn} from 'node:child_process';
import {existsSync,mkdirSync,mkdtempSync,rmSync,writeFileSync,readFileSync} from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {makeWorkspace,PROJECT,RESULTS,sleep} from './harness.mjs';

const SHOTS=path.join(PROJECT,'tests/assignment3/evidence/screenshots');mkdirSync(SHOTS,{recursive:true});mkdirSync(RESULTS,{recursive:true});
const PORT=4296,DEBUG=9333,BASE=`http://127.0.0.1:${PORT}`;
const browserPath=[process.env.NEI_BROWSER,'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe','C:/Program Files/Microsoft/Edge/Application/msedge.exe','C:/Program Files/Google/Chrome/Application/chrome.exe','/usr/bin/google-chrome','/usr/bin/chromium'].find(p=>p&&existsSync(p));
if(!browserPath){console.error('No Edge or Chrome found. Set NEI_BROWSER to the browser executable.');process.exit(2);}

// ---- application under test and browser -----------------------------------------------------------
const root=makeWorkspace(),state=mkdtempSync(path.join(os.tmpdir(),'nei-a3-ui-'));
const server=spawn(process.execPath,['backend/server.mjs'],{cwd:PROJECT,env:{...process.env,PORT:String(PORT),NEI_ROOT:root,NEI_HISTORY_PATH:path.join(state,'history.json'),NEI_REVIEWS_PATH:path.join(root,'data/hard/reviews.json')},stdio:'ignore',windowsHide:true});
const browser=spawn(browserPath,['--headless=new',`--remote-debugging-port=${DEBUG}`,`--user-data-dir=${path.join(state,'profile')}`,'--no-first-run','--no-default-browser-check','--disable-gpu','--disable-extensions','--window-size=1366,900','about:blank'],{stdio:'ignore',windowsHide:true});
const stop=()=>{try{server.kill();}catch{}try{browser.kill();}catch{}};
process.on('exit',stop);
async function until(check,ms=15000,what='condition'){const end=Date.now()+ms;for(;;){try{const v=await check();if(v)return v;}catch{}if(Date.now()>end)throw new Error('Timed out waiting for '+what);await sleep(80);}}
await until(async()=>(await fetch(BASE+'/api/health')).ok,15000,'the server');
const target=await until(async()=>(await (await fetch(`http://127.0.0.1:${DEBUG}/json`)).json()).find(t=>t.type==='page'),20000,'the browser');
const socket=new WebSocket(target.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{socket.onopen=resolve;socket.onerror=reject;});
let nextId=0;const waiting=new Map(),problems=[];
socket.onmessage=event=>{const m=JSON.parse(event.data);
 if(m.id&&waiting.has(m.id)){const {resolve,reject}=waiting.get(m.id);waiting.delete(m.id);m.error?reject(new Error(m.error.message)):resolve(m.result);return;}
 if(m.method==='Runtime.exceptionThrown')problems.push('exception: '+(m.params.exceptionDetails.exception?.description||m.params.exceptionDetails.text).split('\n')[0]);
 if(m.method==='Runtime.consoleAPICalled'&&m.params.type==='error')problems.push('console.error: '+m.params.args.map(a=>a.value??a.description).join(' ').slice(0,160));
 if(m.method==='Log.entryAdded'&&m.params.entry.level==='error')problems.push('browser log: '+m.params.entry.text.slice(0,160)+' '+(m.params.entry.url||''));};
const cdp=(method,params={})=>new Promise((resolve,reject)=>{const id=++nextId;waiting.set(id,{resolve,reject});socket.send(JSON.stringify({id,method,params}));});
for(const domain of ['Page','Runtime','Log','Profiler'])await cdp(domain+'.enable');
await cdp('Profiler.startPreciseCoverage',{callCount:true,detailed:true});
const viewport=(width,height,mobile=false)=>cdp('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile});
await viewport(1366,900);

const source=readFileSync(path.join(PROJECT,'frontend/app.js'),'utf8'),hit=new Uint8Array(source.length),functions=new Map();let loadsMerged=0;
async function collect(){for(const load of (await cdp('Profiler.takePreciseCoverage')).result.filter(s=>s.url.endsWith('/app.js'))){loadsMerged++;const one=new Uint8Array(source.length);
 for(const f of load.functions){for(const r of f.ranges)one.fill(r.count>0?1:0,r.startOffset,Math.min(r.endOffset,source.length));
  const key=f.ranges[0].startOffset+'-'+f.ranges[0].endOffset,seen=functions.get(key)||{name:f.functionName,called:false};seen.called=seen.called||f.ranges[0].count>0;functions.set(key,seen);}
 for(let i=0;i<source.length;i++)hit[i]|=one[i];}}
const reload=async()=>{await collect();await cdp('Page.rel'+'oad');await until(()=>js(`document.readyState==='complete'`));};
const js=async expression=>{const r=await cdp('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});if(r.exceptionDetails)throw new Error('Page script failed: '+(r.exceptionDetails.exception?.description||r.exceptionDetails.text));return r.result.value;};
const settle=()=>until(()=>js(`!document.querySelector('#content .loading')`),15000,'the page to finish loading').then(()=>sleep(150));
const open=async page=>{await js(`location.hash='${page}'`);await until(()=>js(`document.title.includes(' | Evidence Aware NEI')&&location.hash==='#${page}'`),8000,'route '+page).catch(()=>{});await settle();};
const shot=async name=>{const r=await cdp('Page.captureScreenshot',{format:'png'});writeFileSync(path.join(SHOTS,name+'.png'),Buffer.from(r.data,'base64'));return name+'.png';};
const type=(selector,text)=>js(`(()=>{const el=document.querySelector(${JSON.stringify(selector)});el.value=${JSON.stringify(text)};el.dispatchEvent(new Event('input',{bubbles:true}));})()`);
const click=selector=>js(`document.querySelector(${JSON.stringify(selector)}).click()`);
const text=selector=>js(`(document.querySelector(${JSON.stringify(selector)})?.innerText||'').trim()`);
const api=async(route,options)=>(await fetch(BASE+route,options)).json();

// ---- runner ---------------------------------------------------------------------------------------
const rows=[],save=()=>writeFileSync(path.join(RESULTS,'ui.json'),JSON.stringify({suite:'ui',executed_at:new Date().toISOString(),browser:path.basename(browserPath),rows},null,1));
const ok=(condition,message)=>{if(!condition)throw new Error(message);};
async function tc(meta,fn){
 const row={...meta,actual:'',status:'Fail',evidence:''},notes=[];rows.push(row);
 try{await fn(t=>notes.push(String(t)));row.status='Pass';}catch(e){notes.push('ASSERTION FAILED: '+e.message.split('\n')[0]);}
 try{row.evidence=await shot(meta.id);}catch{}
 row.actual=notes.join('; ');save();console.log(`${row.status.toUpperCase().padEnd(4)}  ${meta.id}  ${meta.title}`);
}
const B='Black-box (UI)',R='Regression (UI)',PRE='Application open in a headless browser at 1366 x 900; server on a private copy of the delivered data.';
const TITLES={overview:'Overview',verify:'Verify a claim',dataset:'Dataset explorer',training:'Model training',history:'Prediction history',review:'Hard NEI review',evaluation:'Evaluation',pipeline:'Pipeline'};

await cdp('Page.navigate',{url:BASE+'/'});await until(()=>js(`document.readyState==='complete'`));await settle();

await tc({id:'UI-01',type:B,title:'Overview page loads with the project figures',feature:'Overview page',requirement:'FR-01 to FR-11',technique:'Equivalence partitioning (valid)',pre:PRE,steps:'Open the application address.',input:'http://127.0.0.1:4296/',expected:'Title "Overview | Evidence Aware NEI"; the page shows 1,882 pairs and 5,183 source documents; the provisional-run notice is visible.'},async note=>{
 const title=await js('document.title'),body=await text('#content');note(`title "${title}"; shows 1,882 ${body.includes('1,882')}; shows 5,183 ${body.includes('5,183')}; provisional notice ${body.includes('Provisional run')}`);
 ok(title==='Overview | Evidence Aware NEI','wrong title');ok(body.includes('1,882')&&body.includes('5,183'),'figures missing');ok(body.includes('Provisional run'),'provisional notice missing');});

await tc({id:'UI-02',type:B,title:'Navigation between all eight pages',feature:'Navigation',requirement:'NFR-05',technique:'State transition',pre:PRE,steps:'Click each of the eight links in the side menu in turn; then enter the unknown address #nowhere.',input:'8 menu links; #nowhere',expected:'Each click shows the page of that name (browser title and heading bar) and marks the link as current. The unknown address returns to Overview.'},async note=>{
 const seen=[];for(const [page,title] of Object.entries(TITLES)){await click(`[data-nav="${page}"]`);await until(()=>js(`document.title==='${title} | Evidence Aware NEI'`),6000,'title of '+page);await settle();
  const crumb=await text('#breadcrumb'),current=await js(`document.querySelector('[data-nav="${page}"]').classList.contains('active')||document.querySelector('[data-nav="${page}"]').getAttribute('aria-current')==='page'`);seen.push(`${page}:${crumb===title&&current?'ok':'WRONG'}`);ok(crumb===title,'heading bar shows '+crumb);ok(current,'menu link not marked current on '+page);}
 await js(`location.hash='nowhere'`);await until(()=>js(`location.hash==='#overview'`),5000,'redirect to overview');note(seen.join(' ')+'; #nowhere -> '+await js('location.hash'));});

await tc({id:'UI-03',type:B,title:'Verify a claim with a held-out example',feature:'Verify a claim page',requirement:'FR-07 / FR-08',technique:'Equivalence partitioning (valid)',pre:PRE,steps:'Open Verify a claim; click the example button "Refute"; click "Analyze evidence".',input:'REFUTE validation example',expected:'The claim and evidence boxes are filled and the true label REFUTE is shown. After analysis a predicted relationship, three probabilities, the confidence and a line comparing the prediction with the true label are shown.'},async note=>{
 await open('verify');await click('[data-sample="REFUTE"]');const filled=await js(`document.querySelector('#claim').value.length>10&&document.querySelector('#evidence').value.length>20`),meta=await text('#sample-meta');
 await click('#verify-submit');await until(()=>js(`!!document.querySelector('#result .result-label')`),10000,'the result');const label=await text('#result .result-label strong'),truth=await text('#result .truth-line'),result=await text('#result');
 note(`boxes filled ${filled}; "${meta.slice(-22)}"; predicted "${label}"; "${truth}"; probabilities shown ${['SUPPORT','REFUTE','NEI'].every(l=>result.toUpperCase().includes(l)||result.includes('Not Enough'))}`);
 ok(filled,'example not filled in');ok(meta.includes('True label: REFUTE'),'true label not shown');ok(['SUPPORT','REFUTE','Not Enough Information'].includes(label),'no predicted label');ok(/True label: REFUTE/.test(truth)&&/(matches|does not match)/.test(truth),'comparison line missing');});

await tc({id:'UI-04',type:B,title:'Editing the input clears the old result',feature:'Verify a claim page',requirement:'FR-07',technique:'State transition',pre:'UI-03 has left a result on the page.',steps:'Type one more word into the claim box.',input:'claim + " again"',expected:'The previous result and the true-label note disappear at once, so that a result is never shown next to text it was not computed from. The character counter follows the text.'},async note=>{
 const before=await js(`document.querySelector('#claim').value`);await type('#claim',before+' again');const gone=await js(`!document.querySelector('#result .result-label')`),meta=await text('#sample-meta'),count=await text('#claim-count');
 note(`result removed ${gone}; example note "${meta}"; counter "${count}" for ${before.length+6} characters`);ok(gone,'stale result still shown');ok(meta==='','example note still shown');ok(count.includes(String(before.length+6)),'counter wrong');});

await tc({id:'UI-05',type:B,title:'Input that is too short',feature:'Verify a claim page',requirement:'FR-07',technique:'Boundary value analysis (claim 9 characters, evidence 19 characters)',pre:PRE,steps:'Enter a claim of 9 characters and evidence of 19 characters; click "Analyze evidence".',input:'claim "123456789"; evidence "1234567890123456789"',expected:'No prediction is shown and nothing is added to the history. The user is told what is wrong (a message on the page or the browser\'s own field message).'},async note=>{
 await open('verify');const before=(await api('/api/history')).items.length;await type('#claim','123456789');await type('#evidence','1234567890123456789');await click('#verify-submit');await sleep(900);
 const shown=await js(`!!document.querySelector('#result .result-label')`),message=await text('#verify-error'),native=await js(`[...document.querySelectorAll('#claim,#evidence')].map(e=>e.validationMessage).filter(Boolean).join(' | ')`),after=(await api('/api/history')).items.length;
 note(`prediction shown ${shown}; page message "${message}"; browser field message "${native.slice(0,90)}"; history ${before} -> ${after}`);ok(!shown,'a prediction was shown');ok(after===before,'history grew');ok(message||native,'the user is not told why nothing happened');});

await tc({id:'UI-06',type:B,title:'Text containing HTML is shown as text',feature:'Verify a claim and history pages',requirement:'NFR-04',technique:'Error guessing (cross-site scripting)',pre:PRE,steps:'Enter a claim that contains an <img> tag with an onerror script; analyze it; open Prediction history.',input:'claim <img src=x onerror="window.__xss=1"> aspirin lowers heart attack risk',expected:'The tag is displayed as plain text on both pages. No image element is created from it and the script does not run (window.__xss stays undefined).'},async note=>{
 await open('verify');await type('#claim','<img src=x onerror="window.__xss=1"> aspirin lowers heart attack risk');await type('#evidence','A randomised trial found that daily aspirin lowered the rate of myocardial infarction.');await click('#verify-submit');await until(()=>js(`!!document.querySelector('#result .result-label')`),10000,'the result');
 await open('history');await sleep(300);const visible=(await text('#content')).includes('<img src=x'),injected=await js(`document.querySelectorAll('#content img[src="x"]').length`),ran=await js(`typeof window.__xss`);
 note(`shown as text in history ${visible}; injected <img> elements ${injected}; window.__xss ${ran}`);ok(visible,'text not displayed');ok(injected===0,'an element was created from user text');ok(ran==='undefined','script ran');});

await tc({id:'UI-07',type:B,title:'Prediction history lists the stored predictions',feature:'Prediction history page',requirement:'FR-07',technique:'Equivalence partitioning (valid)',pre:'Two predictions were made in UI-03 and UI-06.',steps:'Open Prediction history.',input:'none',expected:'Both predictions are listed, newest first, each with its label and confidence; a CSV export link to /api/history/export is offered.'},async note=>{
 await open('history');const stored=(await api('/api/history')).items,body=await text('#history-panel'),link=await js(`!!document.querySelector('a[href="/api/history/export"]')`),first=body.indexOf('<img src=x'),second=body.indexOf(stored[1].claim.slice(0,25));
 note(`stored ${stored.length}; both listed ${first>=0&&second>=0}; newest first ${first<second}; export link ${link}`);ok(stored.length===2,'expected 2 stored predictions');ok(first>=0&&second>=0&&first<second,'order or content wrong');ok(link,'export link missing');});

await tc({id:'UI-08',type:B,title:'Dataset explorer: filter by label and split',feature:'Dataset explorer page',requirement:'FR-01',technique:'Decision table',pre:PRE,steps:'Open Dataset explorer; choose label NEI; then also choose split final-test.',input:'label = NEI; split = final-test',expected:'After the first choice every row is NEI and the count is 1,109. After the second, the count is 173: the number of final-test NEI pairs counted directly in data/pairs.json.'},async note=>{
 await open('dataset');await js(`(()=>{const s=document.querySelector('#label-filter');s.value='NEI';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);await until(()=>js(`document.querySelector('#dataset-table').innerText.includes('1,109 matching')`),8000,'the NEI filter');
 const labels=await js(`[...document.querySelectorAll('#dataset-table td[data-label="Label"]')].map(td=>td.innerText.trim())`);await js(`(()=>{const s=document.querySelector('#split-filter');s.value='final-test';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);
 const want=JSON.parse(readFileSync(path.join(PROJECT,'data/pairs.json'),'utf8')).filter(p=>p.label==='NEI'&&p.split==='final-test').length;await until(()=>js(`document.querySelector('#dataset-table').innerText.includes('${want} matching')`),8000,'the split filter');
 note(`rows ${labels.length}, labels ${[...new Set(labels)].join('/')}; "1,109 matching records"; with split: "${want} matching records" (file count ${want})`);ok(labels.length===12&&labels.every(l=>/NEI|Not Enough/i.test(l)),'a row is not NEI');ok(want===173,'final-test NEI count in the file is '+want);});

await tc({id:'UI-09',type:B,title:'Dataset explorer: search, empty result and paging',feature:'Dataset explorer page',requirement:'FR-01',technique:'Boundary value analysis (first page, next page, no result)',pre:PRE,steps:'Reload the page; check the paging buttons; click Next; click Previous; search for "zzqqxxyy".',input:'Next, Previous, search "zzqqxxyy"',expected:'On page 1 Previous is disabled. Next shows "Page 2 / 157" and enables Previous; Previous returns to page 1. The search shows 0 matching records and no table rows, without an error.'},async note=>{
 await reload();await open('dataset');await until(()=>js(`!!document.querySelector('#prev-page')`),8000,'the table');
 const first=await js(`document.querySelector('#prev-page').disabled`);await click('#next-page');await until(()=>js(`document.querySelector('#dataset-table').innerText.includes('Page 2 / 157')`),8000,'page 2');const second=await js(`document.querySelector('#prev-page').disabled`);
 await click('#prev-page');await until(()=>js(`document.querySelector('#dataset-table').innerText.includes('Page 1 / 157')`),8000,'page 1');
 await type('#dataset-query','zzqqxxyy');await js(`document.querySelector('#dataset-search').requestSubmit()`);await until(()=>js(`document.querySelector('#dataset-table').innerText.includes('0 matching')||/no (records|results|matching)/i.test(document.querySelector('#dataset-table').innerText)`),8000,'the empty result');
 const rowsShown=await js(`document.querySelectorAll('#dataset-table td[data-label="Label"]').length`),body=await text('#dataset-table');note(`Previous disabled on page 1 ${first}; after Next: Page 2 / 157, Previous disabled ${second}; back to Page 1; search: rows ${rowsShown}, text "${body.replace(/\s+/g,' ').slice(0,70)}"`);
 ok(first===true&&second===false,'paging buttons wrong');ok(rowsShown===0,'rows shown for an impossible search');});

await tc({id:'UI-10',type:B,title:'Dataset explorer: inspect one record',feature:'Dataset explorer page',requirement:'FR-01',technique:'Equivalence partitioning (valid)',pre:PRE,steps:'Clear the search; click "Inspect record" on the first row; close the dialog.',input:'first row',expected:'A dialog opens with the claim, the evidence passage, the source document identifier and the split of that record. Closing it returns to the table.'},async note=>{
 await type('#dataset-query','');await js(`document.querySelector('#dataset-search').requestSubmit()`);await until(()=>js(`document.querySelectorAll('[data-record]').length===12`),8000,'the table');const first=(await api('/api/dataset')).items[0];
 await click('[data-record="0"]');await until(()=>js(`!!document.querySelector('#record-dialog-title')`),5000,'the dialog');const dialog=await js(`document.querySelector('#record-dialog-title').closest('dialog,[role="dialog"],.dialog,.modal')?.innerText||document.body.innerText`);
 const has=[dialog.includes(first.claim.slice(0,30)),dialog.includes(first.evidence.slice(0,30)),dialog.includes(String(first.claim_id)),dialog.includes(first.split)];await click('[data-close-record]');await sleep(250);const closed=await js(`!document.querySelector('#record-dialog-title')||!document.querySelector('#record-dialog-title').offsetParent`);
 note(`dialog shows claim ${has[0]}, evidence ${has[1]}, claim ID ${has[2]}, split ${has[3]}; closed ${closed}`);ok(has.every(Boolean),'record details missing');ok(closed,'dialog did not close');});

await tc({id:'UI-11',type:B,title:'Hard NEI review: name required, decision recorded',feature:'Hard NEI review page',requirement:'FR-04',technique:'State transition',pre:PRE+' No reviewer name stored; no reviews.',steps:'Open Hard NEI review; click "Insufficient" on the first candidate without a name; enter the name "Ui Tester" and confirm; click "Insufficient" on the first candidate again.',input:'reviewer "Ui Tester"; decision insufficient',expected:'Without a name nothing is saved and the message "Enter your reviewer name first." appears. With the name, the decision is saved (1 review for that candidate on the server) and the candidate leaves the to-do list.'},async note=>{
 await js(`localStorage.removeItem('nei-reviewer')`);await reload();await open('review');await until(()=>js(`document.querySelectorAll('[data-card]').length>0`),8000,'the candidates');
 const firstClaim=await text('[data-card="0"] .review-meta');await click('[data-card="0"] [data-decision="insufficient"]');await sleep(300);const toast=await text('#toast'),saved0=(await api('/api/hard-nei?show=all')).summary.reviewed_once;
 await type('#reviewer-name','Ui Tester');await js(`document.querySelector('#reviewer-form').requestSubmit()`);await until(()=>js(`document.querySelectorAll('[data-card]').length>0`),8000,'the candidates');await click('[data-card="0"] [data-decision="insufficient"]');
 await until(async()=>(await api('/api/hard-nei?show=all')).summary.reviewed_once===1,8000,'the review to be saved');await until(()=>js(`document.querySelector('[data-card="0"] .review-meta')?.innerText.trim()!==${JSON.stringify(firstClaim)}`),8000,'the list to refresh');
 const mine=(await api('/api/hard-nei?show=done&reviewer=Ui%20Tester')).total,todo=(await api('/api/hard-nei?show=todo&reviewer=Ui%20Tester')).total;note(`without name: message "${toast}", reviews saved ${saved0}; with name: done ${mine}, to-do ${todo}; first card changed true`);
 ok(/reviewer name first/i.test(toast)&&saved0===0,'decision accepted without a name');ok(mine===1&&todo===172,'decision not recorded');});

await tc({id:'UI-12',type:B,title:'Evaluation page shows the results and the three plots',feature:'Evaluation page',requirement:'FR-09 / FR-10',technique:'Equivalence partitioning (valid)',pre:PRE,steps:'Open Evaluation.',input:'none',expected:'The provisional notice is shown. The metric values of the easy and hard tests are shown (for example NEI-F1 0.9485 and 0.0633). All three plot images load.'},async note=>{
 await open('evaluation');await until(()=>js(`document.querySelectorAll('img.plot').length===3&&[...document.querySelectorAll('img.plot')].every(i=>i.complete)`),12000,'the plots');
 const sizes=await js(`[...document.querySelectorAll('img.plot')].map(i=>i.naturalWidth)`),body=await text('#content');note(`plots loaded widths ${sizes.join(', ')}; provisional notice ${body.includes('Provisional')}; shows 0.9485 ${body.includes('0.9485')||body.includes('0.948')}; shows 0.0633 ${body.includes('0.0633')||body.includes('0.063')}`);
 ok(sizes.length===3&&sizes.every(w=>w>0),'a plot did not load');ok(body.includes('Provisional'),'notice missing');ok((body.includes('0.9485')||body.includes('0.948'))&&(body.includes('0.0633')||body.includes('0.063')),'metric values missing');});

await tc({id:'UI-13',type:B,title:'Pipeline page: stage table and a run from the browser',feature:'Pipeline page',requirement:'NFR-02 / FR-11',technique:'State transition',pre:PRE+' All 11 checkpoints valid.',steps:'Open Pipeline; choose the rehearsal (provisional) policy; click Run; wait for the run to end.',input:'policy provisional-unreviewed',expected:'Before: 11 stages listed, all "Completed". After the run the page reports 11 of 11 stages complete and every stage still shows "Completed" (checkpoints were reused).'},async note=>{
 await open('pipeline');await until(()=>js(`document.querySelectorAll('#pipeline-body .status-pill').length>=11`),8000,'the stage table');const before=await js(`[...document.querySelectorAll('#pipeline-body .status-pill')].map(p=>p.innerText.trim())`);
 await js(`(()=>{const s=document.querySelector('#pipeline-policy');s.value='provisional-unreviewed';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);await js(`document.querySelector('#pipeline-form').requestSubmit()`);
 await until(async()=>(await api('/api/pipeline')).job.status==='completed',120000,'the run');await until(()=>js(`/11 of 11/.test(document.querySelector('#content').innerText)`),15000,'the page to show the outcome');
 const after=await js(`[...document.querySelectorAll('#pipeline-body .status-pill')].map(p=>p.innerText.trim())`),job=(await api('/api/pipeline')).job;note(`before: ${before.filter(x=>x==='Completed').length} of ${before.length} pills "Completed"; job "${job.message}"; after: ${after.filter(x=>x==='Completed').length} "Completed"`);
 ok(before.filter(x=>x==='Completed').length>=11,'not all stages completed before');ok(/11 of 11/.test(job.message),'run did not complete');ok(after.filter(x=>x==='Completed').length>=11,'a stage lost its completed state');});

await tc({id:'UI-14',type:B,title:'Narrow phone screen (375 pixels)',feature:'All pages',requirement:'NFR-05',technique:'Boundary value analysis (smallest supported width)',pre:'Viewport changed to 375 x 812.',steps:'Open each of the eight pages at 375 pixels width and measure the page width.',input:'viewport 375 x 812',expected:'No page is wider than the screen (no sideways scrolling); the menu button is visible.'},async note=>{
 await viewport(375,812,true);await reload();const widths={};
 for(const page of Object.keys(TITLES)){await open(page);await sleep(250);widths[page]=await js(`document.documentElement.scrollWidth`);}
 const menu=await js(`!!document.querySelector('#mobile-menu')?.offsetParent`);await open('evaluation');note(Object.entries(widths).map(([p,w])=>`${p} ${w}`).join(', ')+`; menu button visible ${menu}`);
 ok(Object.values(widths).every(w=>w<=375),'a page is wider than 375 px');ok(menu,'menu button not visible');});
await viewport(1366,900);await reload();await settle();

// ---- regression: changes made to the interface earlier in the project ----------------------------
await tc({id:'RG-22',type:R,title:'Model training page has no Train button',feature:'Model training page',requirement:'Change request: remove the Train button',technique:'Selective regression (removed feature)',change:'C2',pre:PRE,steps:'Open Model training; look for any button or link that starts training; read the command shown.',input:'none',expected:'No button with "Train" in its label and no training log or status element. The page shows the command python -m pipeline run --force P07 and the saved training results.'},async note=>{
 await open('training');const buttons=await js(`[...document.querySelectorAll('#content button,#content a.button')].map(b=>b.innerText.trim()).filter(t=>/train/i.test(t))`),old=await js(`document.querySelectorAll('#training-log,#training-status').length`),body=await text('#content');
 note(`buttons mentioning training ${JSON.stringify(buttons)}; old log/status elements ${old}; command shown ${body.includes('python -m pipeline run --force P07')}; shows validation result ${/81\.6|0\.816|81\.59/.test(body)}`);
 ok(buttons.length===0&&old===0,'training control still present');ok(body.includes('python -m pipeline run --force P07'),'command not shown');});

await tc({id:'RG-23',type:R,title:'Removed project-guide and team block stays removed',feature:'Side menu and Overview',requirement:'Change request: remove the project guide and team block',technique:'Selective regression (removed feature)',change:'C2',pre:PRE,steps:'Read all visible text of the side menu and of the Overview page.',input:'none',expected:'No "Project guide" entry and no team or registration-number block; the footer reads "SciFact claim verification experiment".'},async note=>{
 await open('overview');const all=await js(`document.body.innerText`),found=['Project guide','FA23-BSE','Team NEI','Prepared by'].filter(t=>all.includes(t)),footer=await text('footer');
 note(`removed items found ${JSON.stringify(found)}; footer "${footer}"`);ok(found.length===0,'a removed block is back');ok(footer.includes('SciFact claim verification experiment'),'footer text changed');});

await tc({id:'RG-24',type:R,title:'Elements of the five original pages are still present',feature:'Original workbench pages',requirement:'40% baseline behaviour',technique:'Selective regression (pages edited when new pages were added)',change:'C2',pre:PRE,steps:'Open Verify a claim, Dataset explorer and Prediction history and look up the element identifiers used by the 40% version.',input:'18 element identifiers of the 40% frontend',expected:'All identifiers of the 40% frontend still exist, except training-log and training-status, which were removed with the Train button.'},async note=>{
 const groups={verify:['claim','claim-count','evidence','evidence-count','verify-form','verify-submit','verify-error','result','sample-meta'],dataset:['dataset-search','dataset-query','label-filter','split-filter','dataset-table','manifest-download','prev-page','next-page'],history:['history-panel']},missing=[];let total=0;
 for(const [page,ids] of Object.entries(groups)){await open(page);if(page==='dataset')await until(()=>js(`!!document.querySelector('#prev-page')`),8000,'the table');for(const id of ids){total++;if(!(await js(`!!document.getElementById('${id}')`)))missing.push(id);}}
 note(`identifiers checked ${total}; missing ${JSON.stringify(missing)}`);ok(missing.length===0,'missing: '+missing.join(', '));});

await tc({id:'UI-15',type:B,title:'No script error during the whole session',feature:'All pages',requirement:'NFR-05',technique:'Error guessing',pre:'UI-01 to UI-14 and RG-22 to RG-24 have been executed in this browser session.',steps:'Read the browser\'s record of uncaught exceptions, console errors and failed resource loads collected since the start.',input:'none',expected:'0 uncaught exceptions and 0 console errors. The only failed request is the HTTP 400 that UI-05 causes on purpose by submitting input that is too short.'},async note=>{
 const expected400=problems.filter(p=>p.startsWith('browser log:')&&p.includes('status of 400')&&p.includes('/api/predict')),other=problems.filter(p=>!expected400.includes(p));
 note(`uncaught exceptions ${problems.filter(p=>p.startsWith('exception')).length}; console errors ${problems.filter(p=>p.startsWith('console.error')).length}; failed requests ${problems.filter(p=>p.startsWith('browser log')).length} (HTTP 400 on /api/predict from UI-05: ${expected400.length})${other.length?'; other: '+other.slice(0,3).join(' | '):''}`);ok(other.length===0,other[0]);ok(expected400.length===1,'expected exactly one deliberate HTTP 400');});

// ---- which parts of frontend/app.js were executed by these cases ---------------------------------
// Coverage counters belong to one page load, so they are read before every reload and merged.
await collect();
{
 const all=[...functions.values()],called=all.filter(f=>f.called).length;let covered=0,code=0;
 for(let i=0;i<source.length;i++)if(!/\s/.test(source[i])){code++;covered+=hit[i];}
 writeFileSync(path.join(RESULTS,'coverage-frontend.json'),JSON.stringify({file:'frontend/app.js',tool:'Chromium precise coverage (DevTools protocol), merged over '+loadsMerged+' page loads',functions_total:all.length,functions_called:called,characters_total:code,characters_executed:covered,percent_functions:+(called/all.length*100).toFixed(1),percent_code:+(covered/code*100).toFixed(1),named_functions_never_called:[...new Set(all.filter(f=>!f.called&&f.name).map(f=>f.name))]},null,1));
 console.log(`\nfrontend/app.js: ${called} of ${all.length} functions called; ${(covered/code*100).toFixed(1)}% of the code executed`);
}
socket.close();stop();await sleep(300);
for(const folder of [state,root])try{rmSync(folder,{recursive:true,force:true});}catch{}
const failed=rows.filter(r=>r.status!=='Pass');console.log(`ui: ${rows.length-failed.length} passed, ${failed.length} failed${failed.length?' ('+failed.map(r=>r.id).join(', ')+')':''}`);
process.exit(failed.length?1:0);
