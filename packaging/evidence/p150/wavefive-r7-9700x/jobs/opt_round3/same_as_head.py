import json,subprocess,sys,glob,os
EV=sys.argv[1]; R=os.path.expanduser("~/ports/medgemma-2-p150"); B="packaging/evidence/p150/wavefive-r7-9700x/"
def strip(x):
    if isinstance(x,dict): return {k:strip(v) for k,v in x.items() if k != "s" and not any(s in k for s in ("second","_ms","time","build"))}
    if isinstance(x,list): return [strip(v) for v in x]
    return x
def head(rel): return subprocess.run(["git","-C",R,"show","HEAD:"+B+rel],capture_output=True,text=True).stdout
same=diff=0
for f in sorted(glob.glob(EV+"/text_stages.*.json")+glob.glob(EV+"/fast/text_stages.*.json")+glob.glob(EV+"/vision_stages.*.json")):
    rel=os.path.relpath(f,EV)
    if strip(json.load(open(f)))==strip(json.loads(head(rel))): same+=1
    else: diff+=1; print("report differs",rel)
rows_same=rows_diff=0
for f in sorted(glob.glob(EV+"/eval/tt-*.jsonl")):
    rel=os.path.relpath(f,EV)
    a=[strip(json.loads(l)) for l in open(f)]; b=[strip(json.loads(l)) for l in head(rel).splitlines() if l.strip()]
    for x,y in zip(a,b):
        if x==y: rows_same+=1
        else: rows_diff+=1
    if len(a)!=len(b): print("row count", rel, len(a), len(b))
print("stage reports identical", same, "differ", diff, "; eval rows identical", rows_same, "differ", rows_diff)
