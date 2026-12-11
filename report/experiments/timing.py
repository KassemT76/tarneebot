# =============================================================================
#  timing.py  |  Time per card for the search agent
# -----------------------------------------------------------------------------
#  What lives here: average milliseconds per decision for different samples and depths.
#  Who uses it:     run by hand; writes results/time.json.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
import os; os.environ["SLOW"]="1"
from tournament import *
import time, statistics as st
def run(spec,n):
    T=[]
    for seed in range(740000,740000+n):
        g=Game(seed=seed,dealer=seed%4); ag=seat(g,spec,"rule",seed%2,seed)
        while not g.is_deal_over():
            p=g.current_player; o=g.observation_for(p); t=time.perf_counter(); a=ag[p].choose_action(o); t=1000*(time.perf_counter()-t)
            if o.phase==Phase.PLAY and len(o.legal_actions)>1 and p%2==seed%2: T.append(t)
            g.apply_action(p,a)
    T.sort(); r=dict(mean=st.fmean(T),p95=T[int(.95*len(T))],n=len(T)); print(spec,r,flush=True); return r
if __name__=="__main__":
    R={k:run(s,n) for k,s,n in (("rule","rule",40),("sampled","sampled",40),("weighted","weighted",40),("d4","sampled:d=4",40),("d5","sampled:d=5",30),("n50","sampled:n=50",15),("n200","sampled:n=200",6))}
    json.dump(R,open(os.path.join(RESULTS,"time.json"),"w"))
