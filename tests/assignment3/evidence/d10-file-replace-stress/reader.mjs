// Reads one JSON file again and again, as the server does for the pipeline status page.
//   node reader.mjs <file> <milliseconds to run> <pause between reads in ms>
import {readFile} from 'node:fs/promises';
const [target,duration,pause]=[process.argv[2],Number(process.argv[3]),Number(process.argv[4])];let ok=0,errors={};const end=Date.now()+duration;
while(Date.now()<end){try{JSON.parse(await readFile(target,'utf8'));ok++;}catch(e){errors[e.code||e.name]=(errors[e.code||e.name]||0)+1;}await new Promise(r=>setTimeout(r,pause));}
console.log(`reader: ${ok} reads returned complete JSON; reader errors ${JSON.stringify(errors)}`);
