# =============================================================================
#  show_examples.py  |  Prints example deals trick by trick
# -----------------------------------------------------------------------------
#  What lives here: replays the example seeds with the real solver next to an all-rule table.
#  Who uses it:     run by hand to check the qualitative examples.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
import os; os.environ["SLOW"]="1"
from tournament import *
from tarneebot.game.rules import trick_winner
for s,t in ((720095,1),(720011,0),(720937,1),(721885,1),(721360,0),(722238,0)):
    for team in (t,None):
        g=Game(seed=s,dealer=s%4); play_deal(g,seat(g,"sampled","rule",team,s) if team is not None else (RuleAgent(),)*4); r=g.results[-1]
        print("\n",s,"SEARCH team %s"%team if team is not None else "ALL RULE","bidder",g.bidder,"bid",g.bid,g.trump.name,"tricks",r.team_tricks,"made",r.contract_made)
        tot=[0,0]
        for i,tr in enumerate(g.completed_tricks,1):
            pl=getattr(tr,"plays",None) or tr.cards; w=trick_winner(pl,g.trump); tot[w%2]+=1
            print("  %2d"%i," ".join(("*" if x.player==w else "")+f"{x.player}:{x.card}" for x in pl),tot)
