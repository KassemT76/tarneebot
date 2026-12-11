# =============================================================================
#  style_check.py  |  Re-checks the play-style numbers with the real solver
# -----------------------------------------------------------------------------
#  What lives here: same counts as play_style.py, without fast_solver.py.
#  Who uses it:     run by hand.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Playing-style claims again, with the original solver and new deals. Counts only real choices."""
import os; os.environ["SLOW"]="1"
from tournament import *
from collections import Counter
from tarneebot.game.rules import team_of, trick_winner
from tarneebot.game.state import PlayedCard
def style(seed):
    C={"S":Counter(),"R":Counter()}
    for team in (0,1):
        g=Game(seed=seed,dealer=seed%4); ag=seat(g,"sampled","rule",team,seed)
        while not g.is_deal_over():
            p=g.current_player; o=g.observation_for(p); a=ag[p].choose_action(o)
            if o.phase==Phase.PLAY and len(o.legal_actions)>1:
                c=C["S" if p%2==team else "R"]; t=o.current_trick; tr=o.trump; c["dec"]+=1; c["diff"]+=RuleAgent().choose_action(o)!=a
                if t:
                    wins=lambda x: trick_winner(t+(PlayedCard(p,x),),tr)==p
                    can=[x.card for x in o.legal_actions if wins(x.card)]; w=trick_winner(t,tr)
                    if can and len(can)<len(o.legal_actions):
                        k="partner" if team_of(w)==team_of(p) else "opp"
                        c[k]+=1; c[k+"_take"]+=wins(a.card)
                        if k=="partner" and len(t)==3: c["p4"]+=1; c["p4_take"]+=wins(a.card)
                elif team_of(o.bidder)==team_of(p) and any(x.card.suit==tr for x in o.legal_actions) and any(x.card.suit!=tr for x in o.legal_actions):
                    c["lead"]+=1; c["lead_tr"]+=a.card.suit==tr
            g.apply_action(p,a)
    return C
if __name__=="__main__":
    with Pool(4) as p:
        T={"S":Counter(),"R":Counter()}
        for c in p.imap_unordered(style,range(4_000_000,4_000_150)): [T[k].update(c[k]) for k in T]
    for k in T: print(k,dict(T[k]))
