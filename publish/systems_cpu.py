"""CPU systems reference: caching, paged storage, COW, speculation, instrumentation.
No training, paid API, model download or GPU required. See --help.
The fixed model is the Module 1 educational decoder, not a production LLM.
"""
import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from tiny_cpu import E, W1, add, matmul, norm, softmax, transpose, transformer

class PagedKV:
    def __init__(self, block_size=4, blocks=32):
        self.size=block_size
        self.blocks=[{'refs':0,'data':[]} for _ in range(blocks)]
        self.sequences={}
    def create(self, name):
        if name in self.sequences: raise ValueError('Sequence exists')
        self.sequences[name]={'table':[],'length':0}
    def _free(self):
        for i,b in enumerate(self.blocks):
            if b['refs']==0: return i
        raise MemoryError('Out of physical blocks; no state changed')
    def append(self,name,kv):
        s=self.sequences[name];page,slot=divmod(s['length'],self.size)
        if slot==0:
            p=self._free();self.blocks[p]={'refs':1,'data':[]};s['table'].append(p)
        else:
            p=s['table'][page]
            if self.blocks[p]['refs']>1:
                new=self._free()
                self.blocks[new]={'refs':1,'data':self.blocks[p]['data'][:slot]}
                self.blocks[p]['refs']-=1;s['table'][page]=new;p=new
        data=self.blocks[p]['data']
        if slot<len(data):data[slot]=kv
        else:data.append(kv)
        s['length']+=1;self.check()
    def values(self,name):
        s=self.sequences[name]
        return [x for p in s['table'] for x in self.blocks[p]['data']][:s['length']]
    def fork(self,source,dest):
        if dest in self.sequences:raise ValueError('Sequence exists')
        s=self.sequences[source]
        self.sequences[dest]={'table':s['table'][:],'length':s['length']}
        for p in s['table']:self.blocks[p]['refs']+=1
        self.check()
    def truncate(self,name,n):
        s=self.sequences[name]
        if not 0<=n<=s['length']:raise ValueError('Invalid length')
        keep=(n+self.size-1)//self.size
        for p in s['table'][keep:]:
            self.blocks[p]['refs']-=1
            if self.blocks[p]['refs']==0:self.blocks[p]['data']=[]
        s['table']=s['table'][:keep];s['length']=n;self.check()
    def release(self,name):
        self.truncate(name,0);del self.sequences[name];self.check()
    def check(self):
        refs=[0]*len(self.blocks)
        for s in self.sequences.values():
            assert len(s['table'])==(s['length']+self.size-1)//self.size
            for p in s['table']:refs[p]+=1
        assert refs==[b['refs'] for b in self.blocks]

class CachedDecoder:
    """One layer/head. KV payloads stored as (K row,V row), even when equal."""
    def __init__(self,paged=False):
        self.paged=paged;self.ids=[];self.rows=[];self.store=PagedKV()
        self.store.create('main');self.last=None
    def append(self,token):
        t=len(self.ids)
        x=add([E[token]],[[0,t/10,0,-t/10]])
        n=norm(x)[0]
        if self.paged:self.store.append('main',(n[:],n[:]))
        else:self.rows.append((n[:],n[:]))
        kv=self.store.values('main') if self.paged else self.rows
        scores=[sum(a*b for a,b in zip(n,k))/2 for k,v in kv]
        a=softmax(scores)
        att=[[sum(a[i]*kv[i][1][d] for i in range(len(kv))) for d in range(4)]]
        r=add(x,att)
        h=add(r,[[v/4 for v in row] for row in matmul(
            [[max(0,v) for v in row] for row in matmul(norm(r),W1)],transpose(W1))])
        self.last=matmul(norm(h),transpose(E))[0];self.ids.append(token)
        return self.last[:]
    def truncate(self,n):
        if not 0<=n<=len(self.ids):raise ValueError('Invalid length')
        self.ids=self.ids[:n]
        if self.paged:self.store.truncate('main',n)
        else:self.rows=self.rows[:n]
        # Recompute ONLY the cached next-token logits for this reference rollback.
        # Production would retain the relevant logits or recompute deliberately.
        self.last=transformer(self.ids)['logits'][-1] if self.ids else None


def argmax(xs):return max(range(len(xs)),key=xs.__getitem__)

def baseline(prefix,count):
    ids=prefix[:]
    for _ in range(count):ids.append(argmax(transformer(ids)['logits'][-1]))
    return ids

def cached(prefix,count,paged=False):
    model=CachedDecoder(paged)
    for t in prefix:model.append(t)
    for _ in range(count):model.append(argmax(model.last))
    return model.ids

def speculative_greedy(prefix,count,draft_length=3):
    """Teacher-forced reference verification; deliberately imperfect draft.
    Scalar target calls demonstrate correctness, NOT parallel verification speed.
    Fully materialized cache convention; correction is appended after rollback.
    """
    target=CachedDecoder(True)
    for t in prefix:target.append(t)
    events=[]
    while len(target.ids)<len(prefix)+count:
        n=len(target.ids);limit=min(draft_length,len(prefix)+count-n)
        draft=[];draft_ids=target.ids[:]
        for j in range(limit):
            token=argmax(transformer(draft_ids)['logits'][-1])
            if j==1:token=(token+1)%4  # deliberate mismatch exercises rollback
            draft.append(token);draft_ids.append(token)
        predictions=[]
        for token in draft:
            predictions.append(argmax(target.last));target.append(token)
        accepted=0
        while accepted<limit and draft[accepted]==predictions[accepted]:accepted+=1
        correction=predictions[accepted] if accepted<limit else argmax(target.last)
        target.truncate(n+accepted)
        event={'type':'verify','prefix':n,'draft':draft,'accepted':accepted,
               'committed_cache':n+accepted,'pending_token':correction}
        events.append(event)
        if len(target.ids)<len(prefix)+count:target.append(correction)
    return target.ids,events

def rejection_identity(p,q):
    accepted=[min(a,b) for a,b in zip(p,q)]
    residual=[max(0,a-b) for a,b in zip(p,q)]
    mass=sum(residual)
    normalized=[v/mass for v in residual] if mass else [0]*len(p)
    return {'acceptance':sum(accepted),'residual':normalized,
            'marginal':[a+b for a,b in zip(accepted,residual)]}

def categorical(probabilities,rng):
    u=rng.random();cumulative=0.0
    for i,p in enumerate(probabilities):
        cumulative+=p
        if u<cumulative:return i
    return len(probabilities)-1  # floating-point tail only


def corrected_sample(p,q,rng):
    """One exact modified-rejection step on normalized probability vectors."""
    x=categorical(q,rng)
    if rng.random()<min(1.0,p[x]/q[x]):return x,True
    residual=[max(0,a-b) for a,b in zip(p,q)]
    z=sum(residual)
    if z<=0:raise AssertionError('Rejection with no residual mass')
    return categorical([a/z for a in residual],rng),False


def speculative_sample(prefix,count,draft_length=3,seed=7):
    """Distribution-correct reference; full-prefix scalar scoring, no speed claim.
    q is a mixture of current target probabilities and a uniform distribution.
    This is an intentionally transparent proposal, not a cheap production model.
    """
    rng=random.Random(seed);ids=prefix[:]
    while len(ids)<len(prefix)+count:
        base=ids[:];draft=[];qs=[];context=base[:]
        k=min(draft_length,len(prefix)+count-len(ids))
        for _ in range(k):
            p=transformer(context)['probs'][-1]
            q=[.6*x+.4/len(p) for x in p]
            x=categorical(q,rng);draft.append(x);qs.append(q);context.append(x)
        all_accepted=True
        for j,x in enumerate(draft):
            p=transformer(ids)['probs'][-1];q=qs[j]
            if rng.random()<min(1.0,p[x]/q[x]):ids.append(x)
            else:
                residual=[max(0,a-b) for a,b in zip(p,q)];z=sum(residual)
                ids.append(categorical([a/z for a in residual],rng));all_accepted=False;break
        if all_accepted and len(ids)<len(prefix)+count:
            ids.append(categorical(transformer(ids)['probs'][-1],rng))
    return ids


def percentile(values,p):
    a=sorted(values);return a[max(0,math.ceil(p*len(a))-1)]

def benchmark(output):
    workload={'prefix':[0,1,2],'new_tokens':12,'warmup':2,'repetitions':15}
    methods={'full_prefix':lambda:baseline(workload['prefix'],workload['new_tokens']),
             'cached':lambda:cached(workload['prefix'],workload['new_tokens']),
             'paged_reference':lambda:cached(workload['prefix'],workload['new_tokens'],True)}
    expected=methods['full_prefix']();records=[]
    for name,fn in methods.items():
        for _ in range(workload['warmup']):assert fn()==expected
        for i in range(workload['repetitions']):
            start=time.perf_counter_ns();result=fn();elapsed=(time.perf_counter_ns()-start)/1e6
            assert result==expected
            records.append({'mode':name,'iteration':i,'duration_ms':elapsed,'output_tokens':workload['new_tokens']})
    report={'schema':'inference-course-benchmark-v1','provenance':'measured',
            'clock':'perf_counter_ns','runtime':sys.version,'platform':platform.platform(),
            'device':'CPU','model':'fixed toy decoder, one head/layer, D=4',
            'timing_scope':'construction, prefill, generation, cache writes; excludes output validation',
            'workload':workload,'records':records}
    with open(output,'w') as f:json.dump(report,f,indent=2)
    print('Wrote measured local CPU results to',output)
    for name in methods:
        x=[r['duration_ms'] for r in records if r['mode']==name]
        print(name,'median_ms',statistics.median(x),'p95_ms',percentile(x,.95))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--benchmark',metavar='OUTPUT_JSON')
    parser.add_argument('--module',type=int,choices=range(2,13),default=11)
    args=parser.parse_args()
    if args.benchmark:benchmark(args.benchmark);return
    m=args.module
    if m==2:
        from math import sqrt
        q=[1,1];keys=[[1,0],[0,1],[1,1]];print(softmax([sum(a*b for a,b in zip(q,k))/sqrt(2) for k in keys]))
    elif m==3:print('greedy IDs:',baseline([0,1,2],4))
    elif m==4:
        flops=2*1*4096*4096;traffic=(4096+4096*4096+4096)*2
        print('Theoretical FLOPs/byte:',flops/traffic)
    elif m==5:print('KV payload bytes:',2*32*4096*8*128*2)
    elif m in [6,7]:
        p=PagedKV(4,4);p.create('A')
        for t in range(6):p.append('A',t)
        p.fork('A','B');p.append('B',99)
        print('tables:',p.sequences,'refcounts:',[b['refs'] for b in p.blocks]);assert p.values('A')==list(range(6))
    elif m==8:
        print(rejection_identity([.5,.3,.2],[.2,.5,.3]));print('Sampled toy IDs:',speculative_sample([0,1,2],8))
    elif m==9:
        ids,events=speculative_greedy([0,1,2],8);print(json.dumps(events,indent=2));assert ids==baseline([0,1,2],8)
    elif m==10:
        arrival=0;first=4;tokens=[4,5,7];print('TTFT:',first-arrival,'ms; ITLs:',[b-a for a,b in zip(tokens,tokens[1:])],'ms')
    elif m==11:
        expected=baseline([0,1,2],8)
        assert cached([0,1,2],8)==cached([0,1,2],8,True)==speculative_greedy([0,1,2],8)[0]==expected
        print('Full-prefix, cached, paged and greedy speculative outputs match:',expected)
    else:print('Run: python systems_cpu.py --benchmark benchmark.json; import this file in Module 12.')

if __name__=='__main__':main()
