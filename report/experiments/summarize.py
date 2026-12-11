# =============================================================================
#  summarize.py  |  Turns results/*.json into report numbers
# -----------------------------------------------------------------------------
#  What lives here: means, 95% bootstrap confidence intervals, bids made, match wins.
#  Who uses it:     run by hand to print every result; imported by nothing else now.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Summary statistics shared by the figures and the report."""
import json,random,statistics as st,os
H=os.path.dirname(os.path.abspath(__file__)); L=lambda f: json.load(open(os.path.join(H,"results",f))) if os.path.exists(os.path.join(H,"results",f)) else {}
RES=dict(L("results.json")); [RES.update(L(f)) for f in ("extra.json","final.json","depth.json")]; BIG=L("big.json"); BID=L("bid.json"); QUAL=L("qual.json"); INFO=L("info.json"); SPR=L("spread.json"); TIME=L("time.json")
def boot(v,n=5000):
    r=random.Random(3106); b=sorted(st.fmean(r.choices(v,k=len(v))) for _ in range(n)); return b[int(.025*n)],b[int(.975*n)-1]
_c={}
def deal(a,b,src=None):
    d=(src or RES).get(f"deal|{a}|{b}")
    if not d: return None
    k=(a,b,src is BIG)
    if k in _c: return _c[k]
    d=d["data"]; m=[(x["margin"]+y["margin"])/2 for x,y in d]; F=[x for p in d for x in p]; mean=st.fmean(m)
    if len(m)>5000: h=1.96*st.stdev(m)/len(m)**.5; lo,hi=mean-h,mean+h
    else: lo,hi=boot(m)
    o=dict(n=len(F),m=mean,lo=lo,hi=hi)
    for nm,f in (("A",True),("B",False)):
        q=[x for x in F if x["a_decl"]==f]
        o[nm]=dict(n=len(q),made=st.fmean(x["made"] for x in q),bid=st.fmean(x["bid"] for x in q),mae=st.fmean(abs(x["bid"]-x["tricks"]) for x in q),tricks=st.fmean(x["tricks"] for x in q)) if q else None
    _c[k]=o; return o
def match(a,b,src=None):
    d=(src or RES).get(f"match|{a}|{b}")
    if not d: return None
    d=d["data"]; w=[(x["win"]+y["win"])/2 for x,y in d]; m=st.fmean(w)
    if len(w)>2000: h=1.96*st.stdev(w)/len(w)**.5; lo,hi=m-h,m+h
    else: lo,hi=boot(w)
    return dict(n=2*len(w),m=m,lo=lo,hi=hi,deals=st.fmean(x["deals"] for p in d for x in p))
if __name__=="__main__":
    for s,nm in ((RES,""),(BIG,"BIG ")):
        for k in s:
            kind,a,b=k.split("|"); o=(deal if kind=="deal" else match)(a,b,BIG if s is BIG else None)
            print(f"{nm}{k:42s} n={o['n']:6d} {o['m']:+.3f} [{o['lo']:+.3f},{o['hi']:+.3f}]", "" if kind=="match" else {x:{y:round(z,3) for y,z in o[x].items()} for x in "AB" if o[x]}, f"deals {o['deals']:.1f}" if kind=="match" else "")
