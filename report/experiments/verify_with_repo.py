# =============================================================================
#  verify_with_repo.py  |  Re-runs the main results with the repo's own code
# -----------------------------------------------------------------------------
#  What lives here: uses experiments/compare_sampling.run_leg on new seeds.
#  Who uses it:     run by hand; writes results/verify.json.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Independent re-check: repo's own benchmark code + original solver, on seeds never used before."""
import sys,os,json,random,statistics as st
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,"..",".."))
RESULTS=os.path.join(HERE,"results")
from multiprocessing import Pool
from tarneebot.experiments.compare_sampling import run_leg
from tarneebot.agents.sampled_agent import SearchLimits
def one(t):
    a,b,d,seed=t; L=SearchLimits(depth=d,max_nodes=1000); tm={True:[],False:[]}
    x=run_leg(seed,0,(a,b),10,L,tm); y=run_leg(seed,1,(a,b),10,L,tm)
    return (x.score_changes[0]-x.score_changes[1]+y.score_changes[1]-y.score_changes[0])/2, [(r.bidder%2==k,r.contract_made) for r,k in ((x,0),(y,1))]
def comp(seed):
    """How often the solver finishes each depth inside 1000 nodes (real decisions, real sampled deals)."""
    from tarneebot.agents.sampled_agent import AlphaBetaSolver,UniformSampler
    from tarneebot.agents.rule_agent import RuleAgent
    from tarneebot.game.engine import Game
    from tarneebot.game.state import Phase
    g=Game(seed=seed,dealer=seed%4); r=RuleAgent(); rng=random.Random(seed); out=[]
    while not g.is_deal_over():
        p=g.current_player; o=g.observation_for(p)
        if o.phase==Phase.PLAY and len(o.legal_actions)>1 and rng.random()<.15:
            pos=UniformSampler(o).sample(rng)
            for d in (3,4,5): out.append((d,AlphaBetaSolver().solve(pos,SearchLimits(depth=d,max_nodes=1000)).completed_depth))
        g.apply_action(p,r.choose_action(o))
    return out
if __name__=="__main__":
    out={}
    with Pool(14) as pool:
        c=[x for l in pool.map(comp,range(3_000_000,3_000_060),chunksize=2) for x in l]
        for d in (3,4,5):
            v=[q for e,q in c if e==d]; print("depth",d,"finished in budget: %.1f%% of %d"%(100*sum(q>=d for q in v)/len(v),len(v)),flush=True)
        for a,b,d,n in (("ridge","rule",3,20000),("sampled","rule",3,600),("weighted","sampled",3,600),("sampled","rule",4,600)):
            R=pool.map(one,[(a,b,d,2_000_000+i) for i in range(n)],chunksize=2); m=[x[0] for x in R]; q=[z for x in R for z in x[1]]
            rng=random.Random(1); bs=sorted(st.fmean(rng.choices(m,k=n)) for _ in range(2000))
            mk=lambda w: sum(k for f,k in q if f==w)/max(1,sum(f==w for f,k in q))
            print(a,"v",b,"depth",d,"deals",2*n,"%+.3f [%+.3f,%+.3f]"%(st.fmean(m),bs[50],bs[1949]),"made %.3f / %.3f"%(mk(True),mk(False)),flush=True); out[f"{a}|{b}|{d}"]=m
    json.dump(out,open(os.path.join(RESULTS,"verify.json"),"w"))
