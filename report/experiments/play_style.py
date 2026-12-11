# =============================================================================
#  play_style.py  |  Play-style and house-rule statistics
# -----------------------------------------------------------------------------
#  What lives here: how often search and rule agents disagree, trump leads, overtakes, rule frequencies.
#  Who uses it:     run by hand; writes results/qual.json (Section 4.2 and the house-rule numbers).
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Style statistics, auction-weight information test, house-rule frequencies."""
from tournament import *
import math, statistics as st
from tarneebot.game.rules import team_of, trick_winner, can_request_redeal, eligible_suits
from tarneebot.game.state import PlayedCard
from tarneebot.game.cards import deal_cards, SUITS
from tarneebot.agents.sampled_agent import UniformSampler, auction_weight
def style(seed):
    from collections import Counter
    C={"A":Counter(),"B":Counter()}
    for team in (0,1):
        g=Game(seed=seed,dealer=seed%4); ag=seat(g,"sampled","rule",team,seed)
        while not g.is_deal_over():
            p=g.current_player; o=g.observation_for(p); a=ag[p].choose_action(o)
            if o.phase==Phase.PLAY and len(o.legal_actions)>1:
                c=C["A" if p%2==team else "B"]; decl=team_of(o.bidder)==team_of(p); t=o.current_trick
                alt=RuleAgent().choose_action(o); c["dec"]+=1; c["diff"]+=alt!=a
                tr=o.trump; has=any(x.card.suit==tr for x in o.legal_actions)
                if not t:
                    k="dlead" if decl else "olead"
                    if has and any(x.card.suit!=tr for x in o.legal_actions): c[k]+=1; c[k+"_tr"]+=a.card.suit==tr
                    c["lead"]+=1; c["lead_hi"]+=a.card.rank>=13
                else:
                    w=trick_winner(t,tr); wins=lambda x: trick_winner(t+(PlayedCard(p,x),),tr)==p
                    can=[x.card for x in o.legal_actions if wins(x.card)]
                    if team_of(w)==team_of(p):
                        if can: c["pw"]+=1; c["pw_over"]+=wins(a.card)
                    elif can and len(can)<len(o.legal_actions):
                        c["ow"]+=1; c["ow_duck"]+=not wins(a.card)
                        if len(t)==3: c["ow4"]+=1; c["ow4_duck"]+=not wins(a.card)
                        else: c["ow23"]+=1; c["ow23_duck"]+=not wins(a.card)
            g.apply_action(p,a)
    return C["A"],C["B"]
def info(seed):
    g=Game(seed=seed,dealer=seed%4); r=RuleAgent(); out={}
    while g.phase!=Phase.DEAL_OVER and g.phase!=Phase.MATCH_OVER:
        p=g.current_player; o=g.observation_for(p)
        if o.phase==Phase.PLAY:
            k=len(o.completed_tricks)
            if not o.current_trick and k in (0,4,8) and k not in out:
                s=UniformSampler(o); rng=random.Random(seed); w=[auction_weight(o,s.sample(rng)) for _ in range(200)]; tw=auction_weight(o,position_from_game(g))
                m=sum(w)/len(w); ess=sum(w)**2/sum(x*x for x in w); out[k]=(math.log(tw/m), ess/len(w), sum(x<tw for x in w)/len(w), math.log10(s.possible_deals))
        g.apply_action(p,r.choose_action(o))
    return out,[e.bid for e in g.auction]
if __name__=="__main__":
    from collections import Counter
    with Pool(3) as pool:
        A,B=Counter(),Counter()
        for a,b in pool.imap_unordered(style,range(700000,700150),chunksize=5): A+=a; B+=b
        R={}
        for n,c in (("sampled",A),("rule",B)):
            R[n]={"decisions":c["dec"],"differs_from_rule":c["diff"]/c["dec"],**{k:(c[k+s]/c[k],c[k]) for k,s in (("dlead","_tr"),("olead","_tr"),("lead","_hi"),("pw","_over"),("ow","_duck"),("ow4","_duck"),("ow23","_duck")) if c[k]}}
            print(n,R[n],flush=True)
        I=pool.map(info,range(710000,710600),chunksize=10); R["info"]={}
        for k in (0,4,8):
            v=[x[0][k] for x in I if k in x[0]]; ll=[a[0] for a in v]
            R["info"][k]=dict(n=len(v),mean_llr=st.mean(ll),se=st.stdev(ll)/len(ll)**.5,median_llr=st.median(ll),ess=st.mean(a[1] for a in v),rank=st.mean(a[2] for a in v),log10deals=st.mean(a[3] for a in v)); print("info",k,R["info"][k],flush=True)
    rng=random.Random(1); n=200000; h=[deal_cards(rng) for _ in range(n//4)]
    R["redeal_hand"]=sum(can_request_redeal(x) for d in h for x in d)/n; R["redeal_deal"]=sum(any(can_request_redeal(x) for x in d) for d in h)/(n/4)
    R["long7"]=sum(any(sum(c.suit==s for c in x)>=7 for s in SUITS) for d in h for x in d)/n; R["long7_deal"]=sum(any(any(sum(c.suit==s for c in x)>=7 for s in SUITS) for x in d) for d in h)/(n/4)
    print({k:R[k] for k in R if k.startswith(("redeal","long"))})
    json.dump(R,open(os.path.join(RESULTS,"qual.json"),"w"))
