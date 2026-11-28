/* CPU educational models. No GPU performance is measured here. */
(function(root){
const C=root.CourseMath||(typeof require!=='undefined'?require('./math.js'):null);
const clone=x=>JSON.parse(JSON.stringify(x));
class Pages{
 constructor(size=4,count=8){this.size=size;this.blocks=Array.from({length:count},()=>({refs:0,data:[]}));this.seq={};}
 create(id){if(this.seq[id])throw Error('Sequence exists');this.seq[id]={table:[],length:0};}
 freeId(){const i=this.blocks.findIndex(b=>b.refs===0);if(i<0)throw Error('Out of physical blocks');return i;}
 append(id,value){const s=this.seq[id];if(!s)throw Error('Unknown sequence');const page=Math.floor(s.length/this.size),offset=s.length%this.size;let p=s.table[page];
 if(offset===0){p=this.freeId();this.blocks[p]={refs:1,data:[]};s.table.push(p);}
 else if(this.blocks[p].refs>1){const old=p;p=this.freeId();this.blocks[p]={refs:1,data:this.blocks[old].data.slice(0,offset)};this.blocks[old].refs--;s.table[page]=p;}
 this.blocks[p].data[offset]=value;s.length++;this.check();return p;}
 fork(a,b){if(this.seq[b])throw Error('Sequence exists');const s=this.seq[a];this.seq[b]={table:s.table.slice(),length:s.length};for(const p of s.table)this.blocks[p].refs++;this.check();}
 truncate(id,n){const s=this.seq[id];if(n<0||n>s.length)throw Error('Invalid logical length');const keep=Math.ceil(n/this.size);for(const p of s.table.slice(keep)){this.blocks[p].refs--;if(!this.blocks[p].refs)this.blocks[p].data=[];}s.table=s.table.slice(0,keep);s.length=n;this.check();}
 release(id){this.truncate(id,0);delete this.seq[id];this.check();}
 values(id){const s=this.seq[id];return s.table.flatMap(p=>this.blocks[p].data).slice(0,s.length);}
 check(){const refs=this.blocks.map(()=>0);for(const s of Object.values(this.seq)){if(s.table.length!==Math.ceil(s.length/this.size))throw Error('Wrong table length');for(const p of s.table)refs[p]++;}refs.forEach((n,i)=>{if(n!==this.blocks[i].refs)throw Error('Refcount mismatch');});}
 snapshot(){return clone({size:this.size,blocks:this.blocks,seq:this.seq});}
}
function kvBytes(layers,tokens,heads,dim,bytes){return 2*layers*tokens*heads*dim*bytes;}
function acceptance(p,q){const mass=p.map((x,i)=>Math.min(x,q[i])),alpha=mass.reduce((a,b)=>a+b,0),tail=p.map((x,i)=>Math.max(0,x-q[i])),z=tail.reduce((a,b)=>a+b,0);return {alpha,mass,residual:z?tail.map(x=>x/z):p.map(()=>0),marginal:mass.map((x,i)=>x+tail[i])};}
function specCost(k,a,draft,verify){let emitted=0;for(let i=0;i<=k;i++)emitted+=a**i;return {emitted,cost:k*draft+verify,tokensPerMs:emitted/(k*draft+verify)};}
function roofline(m,k,n,bytes,bw,peak){const flops=2*m*k*n,traffic=(m*k+k*n+m*n)*bytes,intensity=flops/traffic,bound=Math.min(peak,bw*intensity/1000),memoryMs=traffic/(bw*1e9)*1e3,computeMs=flops/(peak*1e12)*1e3;return {flops,traffic,intensity,bound,memoryMs,computeMs,timeMs:Math.max(memoryMs,computeMs),ridge:peak*1000/bw};}
function scheduler(batch=2){const requests=[{id:'A',arrival:0,prompt:3,want:4},{id:'B',arrival:0,prompt:2,want:2},{id:'C',arrival:2,prompt:4,want:3}].map(x=>({...x,done:0,started:false,times:[]}));const frames=[];let time=0;
 while(requests.some(r=>r.done<r.want)&&time<40){const active=requests.filter(r=>r.arrival<=time&&r.done<r.want).slice(0,batch),events=[];
 for(const r of active){if(!r.started){r.started=true;r.done=1;r.times.push(time+1);events.push({id:r.id,type:'prefill',tokens:r.prompt,emitted:1});}else{r.done++;r.times.push(time+1);events.push({id:r.id,type:'decode',tokens:1,emitted:1});}}
 time++;frames.push({time,events,requests:clone(requests),resident:requests.filter(r=>r.started&&r.done<r.want).reduce((s,r)=>s+r.prompt+r.done-1,0)});}
 return frames;}
function greedy(ids,steps){const out=ids.slice(),frames=[];for(let i=0;i<steps;i++){const s=C.transformer(out),logits=s.logits.at(-1),next=logits.indexOf(Math.max(...logits));frames.push({prefix:out.slice(),logits:logits.slice(),next,processed:out.length});out.push(next);}return frames;}
function onlineAttention(q,k,v,block){let m=-Infinity,l=0,o=v[0].map(()=>0);const frames=[];for(let start=0;start<k.length;start+=block){const scores=k.slice(start,start+block).map(row=>row.reduce((s,x,j)=>s+x*q[j],0)/Math.sqrt(q.length));const m2=Math.max(m,...scores),oldScale=Math.exp(m-m2),weights=scores.map(s=>Math.exp(s-m2)),l2=oldScale*l+weights.reduce((a,b)=>a+b,0);o=o.map((x,d)=>oldScale*x+weights.reduce((sum,w,j)=>sum+w*v[start+j][d],0));m=m2;l=l2;frames.push({start,m,l,o:o.slice(),normalized:o.map(x=>x/l)});}return frames;}
const api={Pages,kvBytes,acceptance,specCost,roofline,scheduler,greedy,onlineAttention};root.Systems=api;if(typeof module!=='undefined')module.exports=api;
})(typeof globalThis!=='undefined'?globalThis:this);
