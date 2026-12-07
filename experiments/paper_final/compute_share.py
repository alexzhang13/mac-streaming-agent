"""Content-free work measure for paper §4 / App E1-E3: share of each segment the agent spends computing (sum of model
step times / segment length), per agent mode, split into user-idle and user-busy segments. Notes per minute depend on which
text the agent reads (note length, speculative-decoding acceptance); this does not.
Usage: python3 experiments/paper_final/compute_share.py experiments/paper_systems/results/fact_v1
"""
import json,glob,re,collections,statistics as st,sys
d=sys.argv[1]
segs=[];rep=None;m=None
for l in open(f"{d}/events.jsonl"):
    e=json.loads(l)
    if e['kind']=='block_start': rep,m=e['rep'],e['mode']
    if e['kind']=='seg_start': cur=(rep,m,e.get('fg'),e['wall'])
    if e['kind']=='seg_end': segs.append((*cur,e['wall']))
share=collections.defaultdict(list)
for f in glob.glob(f"{d}/agent_r*.jsonl"):
    mm=re.search(r'agent_r(\d+)_(.+)\.jsonl',f); rep=int(mm.group(1)); mode=mm.group(2)
    steps=[json.loads(l) for l in open(f)]; steps=[x for x in steps if x.get('kind')=='step']
    for (r,mo,fg,a,b) in segs:
        if r!=rep or mo.replace(':','')!=mode: continue
        busy=sum(x['step_ms'] for x in steps if a<=x['wall']<b)/1000
        share[(mode,'idle' if fg=='idle' else 'busy' if fg in ('frames','stream','build','webgl','launch') else fg)].append(busy/(b-a))
out={}
for k in sorted(share):
    v=share[k]; out[k]=st.fmean(v)
    print(k, 'n',len(v),'mean %.3f cv %.2f min %.2f max %.2f'%(st.fmean(v), st.pstdev(v)/st.fmean(v) if st.fmean(v) else 0, min(v),max(v)))
