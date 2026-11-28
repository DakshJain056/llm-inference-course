/* Deterministic learning math. Number arithmetic is binary64, not GPU FP16. */
(function(root){
const transpose=a=>a[0].map((_,j)=>a.map(r=>r[j]));
function matmul(a,b){if(a[0].length!==b.length)throw Error('Inner dimensions must match');return a.map(r=>b[0].map((_,j)=>r.reduce((s,x,k)=>s+x*b[k][j],0)));}
const add=(a,b)=>a.map((r,i)=>r.map((v,j)=>v+b[i][j]));
function softmax(x){const m=Math.max(...x);if(!Number.isFinite(m))throw Error('At least one finite logit is required');const e=x.map(v=>Math.exp(v-m));const s=e.reduce((a,b)=>a+b,0);return e.map(v=>v/s);}
function norm(a){return a.map(r=>{const m=r.reduce((a,b)=>a+b,0)/r.length;const v=r.reduce((s,x)=>s+(x-m)**2,0)/r.length;return r.map(x=>(x-m)/Math.sqrt(v+1e-5));});}
const E=[[1,0,0,1],[0,1,1,0],[1,1,0,0],[0,0,1,1]];
const W=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
const U=[[1,0,-1,0],[0,1,0,-1],[1,-1,0,0],[0,0,1,-1]];
function attention(x,causal=true){const q=matmul(x,W),k=matmul(x,W),v=matmul(x,W);const scores=matmul(q,transpose(k)).map(r=>r.map(v=>v/2));const masked=scores.map((r,i)=>r.map((v,j)=>causal&&j>i?-Infinity:v));const weights=masked.map(softmax);return {q,k,v,scores,masked,weights,out:matmul(weights,v)};}
function transformer(ids){const emb=ids.map(i=>E[i].slice());const pos=ids.map((_,t)=>[0,t/10,0,-t/10]);const x=add(emb,pos);const n=norm(x);const att=attention(n);const residual=add(x,att.out);const n2=norm(residual);const ff=matmul(matmul(n2,U).map(r=>r.map(x=>Math.max(0,x))),transpose(U)).map(r=>r.map(x=>x/4));const h=add(residual,ff);const final=norm(h);const logits=matmul(final,transpose(E));const probs=logits.map(softmax);return {emb,pos,x,n,att,residual,n2,ff,h,final,logits,probs};}
function matState(a,b,step){const total=a.length*b[0].length*a[0].length;step=Math.max(0,Math.min(total,step));const out=a.map(()=>b[0].map(()=>0));for(let s=0;s<step;s++){const k=s%a[0].length,j=Math.floor(s/a[0].length)%b[0].length,i=Math.floor(s/(a[0].length*b[0].length));out[i][j]+=a[i][k]*b[k][j];}return {out,total,i:Math.min(a.length-1,Math.floor(step/(a[0].length*b[0].length))),j:Math.floor(step/a[0].length)%b[0].length,k:step%a[0].length};}
const api={transpose,matmul,add,softmax,norm,attention,transformer,matState,E,U};if(typeof module!=='undefined')module.exports=api;root.CourseMath=api;
})(typeof globalThis!=='undefined'?globalThis:this);
