# =============================================================================
#  bayes_spread.py  |  Spread of card values across samples
# -----------------------------------------------------------------------------
#  What lives here: checks whether the sampled deals ever disagree on the best card.
#  Who uses it:     run by hand; writes results/spread.json.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
from tournament import *
import statistics as st
def go(seed):
    out=[]
    g=Game(seed=seed,dealer=seed%4); ag=seat(g,"sampled","sampled",0,seed); sm=SampledSearchAgent(seed=1,samples=10)
    while not g.is_deal_over():
        p=g.current_player; o=g.observation_for(p); a=ag[p].choose_action(o)
        if o.phase==Phase.PLAY and len(o.legal_actions)>1:
            v=ag[p].last_stats["mean_values"].values(); out.append((len(o.completed_tricks)+1,max(v)-min(v),ag[p].last_stats["exact_samples"]/10))
        g.apply_action(p,a)
    return out
def trace(seed,team):
    g=Game(seed=seed,dealer=seed%4); ag=seat(g,"sampled:n=20","rule",team,seed); play_deal(g,ag)
    print("seed",seed,"search team",team,"bidder",g.bidder,"bid",g.bid,"trump",g.trump,"tricks",g.team_tricks)
    for i,t in enumerate(g.completed_tricks,1): print("  ",i,[(x.player,str(x.card)) for x in t.plays],"won by",t.winner)
if __name__=="__main__":
    with Pool(3) as p: X=[x for l in p.map(go,range(730000,730100),chunksize=4) for x in l]
    R={k:(len(v),sum(x[1]<.5 for x in v)/len(v),st.median(x[1] for x in v),st.mean(x[2] for x in v)) for k in range(1,13) if (v:=[x for x in X if x[0]==k])}
    for k,v in R.items(): print("trick",k,"n %d  spread<0.5: %.2f  median %.2f exact %.2f"%v)
    print("overall spread<0.5",sum(x[1]<.5 for x in X)/len(X),"spread<0.25",sum(x[1]<.25 for x in X)/len(X),len(X)); json.dump(R,open(os.path.join(RESULTS,"spread.json"),"w"))
    trace(720019,1); trace(720019,0); trace(720003,0); trace(720003,1); trace(720015,0); trace(720011,0)
