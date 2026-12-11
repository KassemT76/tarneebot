# =============================================================================
#  find_examples.py  |  Finds example plays for the qualitative results
# -----------------------------------------------------------------------------
#  What lives here: scans deals for good and bad search-agent plays at default settings.
#  Who uses it:     run by hand; the report's examples are seeds 721360 and 720011.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Example plays with DEFAULT settings (N=10, depth 3). Compared with the same deal where all four players are rule-based."""
from tournament import *
from tarneebot.game.rules import team_of, trick_winner
from tarneebot.game.state import PlayedCard
ORD="23456789TJQKA"
def leg(seed,team):
    g=Game(seed=seed,dealer=seed%4); ag=seat(g,"sampled","rule",team,seed) if team is not None else (RuleAgent(),)*4; ev=[]
    while not g.is_deal_over():
        p=g.current_player; o=g.observation_for(p); a=ag[p].choose_action(o)
        if team is not None and o.phase==Phase.PLAY and p%2==team and len(o.legal_actions)>1:
            alt=RuleAgent().choose_action(o); t=o.current_trick; tr=o.trump; v=ag[p].last_stats["mean_values"]; won=g.team_tricks[team]
            base=dict(k=len(o.completed_tricks)+1,p=p,trick=[(x.player,str(x.card)) for x in t],hand=[str(c) for c in sorted(o.hand,key=lambda c:(c.suit.value,-c.rank))],a=str(a.card),alt=str(alt.card),v={str(c):round(float(x),1) for c,x in (v.items() if hasattr(v,"items") else v)},won=won)
            if a!=alt: 
                tag="other"
                if not t and a.card.suit==tr and team_of(o.bidder)==team: tag="TRUMPLEAD" if p==o.bidder else "PARTNERTRUMP"
                elif t and team_of(trick_winner(t,tr))!=team:
                    wins=lambda x: trick_winner(t+(PlayedCard(p,x),),tr)==p
                    if wins(alt.card) and not wins(a.card) and alt.card.rank>=12 and len(t)<3 and a.card.suit==alt.card.suit: tag="DUCK"
                ev.append((tag,base))
            mine=sorted((c.rank for c in o.hand if c.suit==tr),reverse=True); need=o.bid-won
            if p==o.bidder and 0<need<=3 and mine[:need]==[14,13,12][:need] and len(o.hand)>need and max(float(x) for x in (v.values() if hasattr(v,"values") else [y for _,y in v]))<-5: ev.append(("SUREWIN",base))
        g.apply_action(p,a)
    return g,ev
def go(seed):
    g0,_=leg(seed,None); r0=g0.results[-1]; out=[]
    for team in (0,1):
        g,ev=leg(seed,team); r=g.results[-1]; d=g.bidder%2==team
        for tag,b in ev:
            good=(d and r.contract_made and not r0.contract_made) or (not d and not r.contract_made and r0.contract_made)
            bad=(d and not r.contract_made and r0.contract_made)
            if (tag in("PARTNERTRUMP","DUCK","TRUMPLEAD") and good) or tag=="SUREWIN":
                out.append((tag,dict(seed=seed,team=team,bidder=g.bidder,bid=g.bid,trump=g.trump.name,tricks=r.team_tricks,rule_tricks=r0.team_tricks,bidhand=[str(c) for c in sorted(g.initial_hands[g.bidder],key=lambda c:(c.suit.value,-c.rank))],good=good,bad=bad,**b)))
    return out
if __name__=="__main__":
    with Pool(14) as pool: X=[x for l in pool.imap(go,range(720000,720500),chunksize=4) for x in l]
    json.dump(X,open(os.path.join(RESULTS,"ex2.json"),"w"))
    from collections import Counter; print(Counter(t for t,_ in X))
