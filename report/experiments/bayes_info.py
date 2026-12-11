# =============================================================================
#  bayes_info.py  |  How much the auction weights change the samples
# -----------------------------------------------------------------------------
#  What lives here: measures how uneven the Bayesian sample weights are.
#  Who uses it:     run by hand; writes results/info.json (used to explain why weighting did not help).
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Does each auction model favour the true deal? Positive = informative."""
from tournament import *
import statistics as st, math
from collections import Counter
from tarneebot.agents.sampled_agent import UniformSampler, auction_weight
orig=sa.action_probabilities
def info(seed):
    g=Game(seed=seed,dealer=seed%4); r=RuleAgent(); out={}
    while not g.is_deal_over():
        p=g.current_player; o=g.observation_for(p)
        if o.phase==Phase.PLAY:
            k=len(o.completed_tricks)
            if not o.current_trick and k in (0,4,8) and k not in out:
                S=[UniformSampler(o)]; rng=random.Random(seed); D=[S[0].sample(rng) for _ in range(200)]; T=position_from_game(g); res=[]
                for m in (orig,policy_probabilities):
                    sa.action_probabilities=m; w=[auction_weight(o,d) for d in D]; tw=auction_weight(o,T); mw=sum(w)/len(w)
                    res.append((math.log(tw/mw),sum(w)**2/sum(x*x for x in w)/len(w)))
                sa.action_probabilities=orig; out[k]=res
        g.apply_action(p,r.choose_action(o))
    best=max(r.estimate_tricks(g.initial_hands[g.bidder],s) for s in sa.eligible_suits(g.initial_hands[g.bidder],g.bid))
    return out,g.bid,best,len(g.auction),sum(e.bid is not None for e in g.auction)
if __name__=="__main__":
    with Pool(3) as pool: I=pool.map(info,range(710000,710800),chunksize=10)
    R={}
    for k in (0,4,8):
        for j,n in ((0,"ours"),(1,"policy")):
            v=[x[0][k][j] for x in I if k in x[0]]; ll=[a[0] for a in v]; R[f"{n}{k}"]=dict(n=len(v),llr=st.mean(ll),se=st.stdev(ll)/len(ll)**.5,ess=st.mean(a[1] for a in v)); print(n,k,R[f"{n}{k}"])
    R["bids"]=dict(sorted(Counter(x[1] for x in I).items())); R["gap"]=st.mean(x[2]-x[1] for x in I); R["gap7"]=st.mean(x[2]>=8 for x in I if x[1]==7); R["onebid"]=st.mean(x[4]==1 for x in I); print(R["bids"],"mean (estimate-bid)",R["gap"],"bid7 but est>=8",R["gap7"],"only one bid",R["onebid"])
    json.dump(R,open(os.path.join(RESULTS,"info.json"),"w"))
