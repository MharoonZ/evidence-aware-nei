// Shared helpers for the Assignment 3 test files.
// Every test case is registered with its documentation fields, executed against the
// real application, and written with its actual result to tests/assignment3/results/.
import {test,after} from 'node:test';
import {writeFileSync,mkdirSync,cpSync,mkdtempSync,rmSync,existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import os from 'node:os';
import path from 'node:path';

export const PROJECT=fileURLToPath(new URL('../../',import.meta.url));
export const RESULTS=path.join(PROJECT,'tests/assignment3/results');

// A private copy of data/ and artifacts/, so that no test writes into the project.
export function makeWorkspace({keep=null}={}){
 const root=mkdtempSync(path.join(os.tmpdir(),'nei-a3-'));
 for(const folder of ['data','artifacts'])cpSync(path.join(PROJECT,folder),path.join(root,folder),{recursive:true});
 for(const stale of ['artifacts/workbench-history.json','data/hard/reviews.json'])rmSync(path.join(root,stale),{force:true});
 if(keep)for(const relative of keep.remove)rmSync(path.join(root,relative),{recursive:true,force:true});
 return root;
}

export function suite(name){
 const rows=[];
 // Saved after every case, so a crash later in the file cannot lose earlier results.
 const save=()=>{mkdirSync(RESULTS,{recursive:true});writeFileSync(path.join(RESULTS,name+'.json'),JSON.stringify({suite:name,executed_at:new Date().toISOString(),rows},null,1));};
 const tc=(meta,fn)=>test(`${meta.id} ${meta.title}`,async()=>{
  const row={...meta,actual:'',status:'Fail'};rows.push(row);
  const notes=[],note=text=>{notes.push(String(text));};
  try{await fn(note);row.actual=notes.join('; ');row.status='Pass';}
  catch(error){row.actual=[...notes,'ASSERTION FAILED: '+String(error.message).split('\n').slice(0,2).join(' ').trim()+(error.expected!==undefined?` (expected ${JSON.stringify(error.expected)}, actual ${JSON.stringify(error.actual)})`:'')].join('; ');throw error;}
  finally{save();}
 });
 return tc;
}

// Start the real backend inside this process (so that Node can measure its coverage).
export async function startServer({port,root,extraEnv={}}){
 const scratch=mkdtempSync(path.join(os.tmpdir(),'nei-a3-state-'));
 Object.assign(process.env,{PORT:String(port),NEI_ROOT:root,NEI_HISTORY_PATH:path.join(scratch,'history.json'),NEI_REVIEWS_PATH:path.join(scratch,'reviews.json')},extraEnv);
 await import('../../backend/server.mjs');
 const base=`http://127.0.0.1:${port}`;
 after(()=>{for(const handle of process._getActiveHandles())if(handle?.constructor?.name==='Server'){handle.closeAllConnections?.();handle.close();}
  for(const folder of [scratch,root])if(existsSync(folder))rmSync(folder,{recursive:true,force:true});});
 const call=async(route,options={})=>{
  const response=await fetch(base+route,options),text=await response.text();
  let data=null;try{data=JSON.parse(text);}catch{}
  return {status:response.status,headers:response.headers,text,data};
 };
 const post=(route,value,headers={})=>call(route,{method:'POST',headers:{'Content-Type':'application/json',...headers},body:typeof value==='string'?value:JSON.stringify(value)});
 return {base,call,post,historyPath:process.env.NEI_HISTORY_PATH,reviewsPath:process.env.NEI_REVIEWS_PATH};
}

export const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
