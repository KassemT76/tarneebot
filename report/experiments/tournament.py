# =============================================================================
#  tournament.py  |  Duplicate-deal tournaments between agents
# -----------------------------------------------------------------------------
#  What lives here: the main experiment harness; every number in Tables 1 and 2 and Figure 3.
#  Who uses it:     run as a script, and imported (from tournament import *) by the other scripts.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Tournament harness for the report. Usage: python exp.py <out.json> <job> [job...]"""
import sys, json, random, time, os
from multiprocessing import Pool
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE,"..",".."))
RESULTS=os.path.join(HERE,"results")
from tarneebot.game.engine import Game
from tarneebot.game.state import Phase, PlayCard
from tarneebot.agents.rule_agent import RuleAgent
from tarneebot.agents.random_agent import RandomAgent
from tarneebot.agents.ridge_agent import RidgeAgent
import tarneebot.agents.sampled_agent as sa
from tarneebot.agents.sampled_agent import SampledSearchAgent, SearchLimits, AlphaBetaSolver, position_from_game
from tarneebot.experiments.simulate import play_deal
from tarneebot.game.rules import eligible_suits
import math
if not os.environ.get("SLOW"):
    from fast_solver import FastSolver          # verified identical output (vfast.py); speed only
    sa.AlphaBetaSolver=FastSolver; AlphaBetaSolver=FastSolver

_R=RuleAgent()
def policy_probabilities(hand, high_bid, *, can_pass, eps=0.1):
    """Diagnostic opponent model: the rule bidder's real decision, with probability 1-eps."""
    lo=7 if high_bid is None else high_bid+1; legal=[]; pick=None
    for b in range(lo,14):
        su=eligible_suits(hand,b)
        if su:
            legal.append(b)
            if pick is None and max(_R.estimate_tricks(hand,s) for s in su)>=b: pick=b
    if pick is None and not can_pass: pick=legal[0]
    acts=legal+([None] if can_pass else [])
    if len(acts)==1: return {acts[0]:1.0}
    return {a:(1-eps if a==pick else eps/(len(acts)-1)) for a in acts}

class Smooth(SampledSearchAgent):
    """Diagnostic: same search, smooth leaf evaluation instead of a cliff at the bid."""
    def choose_action(self,o):
        FastSolver.smooth=True
        try: return super().choose_action(o)
        finally: FastSolver.smooth=False

class PolicyWeighted(SampledSearchAgent):
    """Weighted search with the diagnostic opponent model swapped in."""
    def choose_action(self,o):
        keep=sa.action_probabilities; sa.action_probabilities=policy_probabilities
        try: return super().choose_action(o)
        finally: sa.action_probabilities=keep

class RidgeSearch(SampledSearchAgent):
    """Ridge bidding + sampled search (the integrated agent)."""
    def estimate_tricks(self, hand, trump): return RidgeAgent.estimate_tricks(self, hand, trump)

class NoVoid(SampledSearchAgent):
    """Sampler that ignores failures to follow suit."""
    def choose_action(self, o):
        keep=sa.known_voids; sa.known_voids=lambda obs: tuple(frozenset() for _ in range(4))
        try: return super().choose_action(o)
        finally: sa.known_voids=keep

class Oracle(RuleAgent):
    """Cheating upper bound: same depth-limited search on the true hands."""
    def __init__(self, limits): super().__init__(); self.limits=limits; self.game=None
    def choose_action(self, o):
        if o.phase!=Phase.PLAY or len(o.legal_actions)==1: return super().choose_action(o)
        return PlayCard(AlphaBetaSolver().solve(position_from_game(self.game), self.limits).best_card)

def make(spec, seed):
    """spec: rule | random | ridge | <kind>:n=10,d=3,m=1000  kinds: sampled weighted rsampled rweighted novoid oracle"""
    kind,_,opts=spec.partition(":"); o=dict(p.split("=") for p in opts.split(",") if p)
    n,d,m=int(o.get("n",10)),int(o.get("d",3)),int(o.get("m",1000)); L=SearchLimits(depth=d,max_nodes=m)
    if kind=="rule": return RuleAgent()
    if kind=="random": return RandomAgent(seed)
    if kind=="ridge": return RidgeAgent()
    if kind=="oracle": return Oracle(L)
    cls={"sampled":SampledSearchAgent,"weighted":SampledSearchAgent,"rsampled":RidgeSearch,"rweighted":RidgeSearch,"novoid":NoVoid,"pweighted":PolicyWeighted,"smooth":Smooth}[kind]
    return cls(seed=seed,samples=n,limits=L,use_auction_weights=kind.endswith("weighted"))

def seat(game, A, B, team, seed):
    ag=tuple(make(A if s%2==team else B, 4*seed+s) for s in range(4))
    for a in ag:
        if isinstance(a,Oracle): a.game=game
    return ag

def pair(task):
    A,B,seed=task; out=[]
    for team in (0,1):
        g=Game(seed=seed,dealer=seed%4); play_deal(g, seat(g,A,B,team,seed)); r=g.results[-1]
        out.append(dict(margin=r.score_changes[team]-r.score_changes[1-team], a_pts=r.score_changes[team], b_pts=r.score_changes[1-team],
            a_decl=r.bidder%2==team, bid=r.bid, made=r.contract_made, tricks=r.team_tricks[r.bidder%2], a_tricks=r.team_tricks[team], forced=(sum(e.bid is None for e in g.auction)==3 and sum(e.bid is not None for e in g.auction)==1 and g.auction[-1].bid is not None)))
    return seed,out

def match(task):
    A,B,seed=task; out=[]
    for team in (0,1):
        g=Game(seed,target_score=41); ag=seat(g,A,B,team,seed)
        for _ in range(400):
            play_deal(g,ag)
            if g.match_winner is not None: break
            g.start_next_deal()
        out.append(dict(win=None if g.match_winner is None else g.match_winner==team, deals=len(g.results), scores=[g.scores[team],g.scores[1-team]]))
    return seed,out

if __name__=="__main__":
    out=sys.argv[1]; res=json.load(open(out)) if os.path.exists(out) else {}
    with Pool(int(os.environ.get("W","13"))) as pool:
        for job in sys.argv[2:]:
            kind,A,B,n=job.split("|"); n=int(n); key=f"{kind}|{A}|{B}"
            if key in res and len(res[key]["data"])>=n: continue
            t=time.time(); base=500000 if kind=="deal" else 900000
            f=pair if kind=="deal" else match
            data=[o for _,o in sorted(pool.imap_unordered(f,[(A,B,base+i) for i in range(n)],chunksize=4))]
            res[key]=dict(data=data); json.dump(res,open(out,"w"))
            if kind=="deal": print(key,n,"margin/deal %.3f"%(sum(x["margin"] for d in data for x in d)/(2*n)),"%.0fs"%(time.time()-t),flush=True)
            else: print(key,n,"win %.3f"%(sum(bool(x["win"]) for d in data for x in d)/(2*n)),"%.0fs"%(time.time()-t),flush=True)
