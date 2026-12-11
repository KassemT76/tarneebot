# =============================================================================
#  fast_solver.py  |  Faster copy of the alpha-beta solver
# -----------------------------------------------------------------------------
#  What lives here: the same search as agents/sampled_agent.AlphaBetaSolver, using integer cards.
#  Who uses it:     tournament.py, so the big runs finish in hours instead of days.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Speed-only drop-in for AlphaBetaSolver: same nodes, same values, int cards instead of dataclasses."""
import math
from tarneebot.agents import sampled_agent as sa
from tarneebot.game.cards import SUITS, card_key
from tarneebot.game.rules import team_of
SI={s:i for i,s in enumerate(SUITS)}
def cid(c): return SI[c.suit]*13+c.rank-2
SMOOTH=False   # diagnostic only: blend made/failed scores by a logistic chance of making the bid
class FastSolver:
    smooth=False
    def solve(self,state,limits=sa.SearchLimits(),root_team=None):
        root=team_of(state.current_player) if root_team is None else root_team
        if state.terminal: return sa.SearchResult(None,sa.terminal_value(state,root),(),0,0,0,True,"terminal")
        T=SI[state.trump]; pts=[(i%13+1)*(1.6 if i//13==T else 1) for i in range(52)]; okey=[(i//13==T)*100+i%13 for i in range(52)]
        P=pts.__getitem__; O=okey.__getitem__; bt=team_of(state.bidder); bid=state.bid; maxn=limits.max_nodes; inf=math.inf
        nodes=0; cuts=0; table={}; sm=self.smooth
        class Stop(Exception): pass
        def winner(trick,first):
            b=trick[0]; led=b//13; bi=0; bs=200+b if led==T else 100+b%13
            for i in range(1,len(trick)):
                c=trick[i]; s=c//13
                if s==T: v=200+c%13 if led!=T else 200+c
                elif s==led: v=100+c%13
                else: continue
                if v>bs: bs=v; bi=i
            return (first+bi)&3
        def term(t0,t1):
            tr=(t0,t1); ch=[0,0]
            if tr[bt]>=bid: ch[bt]=tr[bt]
            else: ch[bt]=-bid; ch[1-bt]=tr[1-bt]
            return float(ch[root]-ch[1-root])
        def cutoff(hands,cur,t0,t1,trick):
            if t0+t1==13: return term(t0,t1)
            st=[0.0,0.0]
            for s in range(4): st[s&1]+=sum(map(P,hands[s]))
            if trick: st[winner(trick,(cur-len(trick))&3)&1]+=13
            rem=13-(t0+t1); tot=sum(st)
            est=[(t0,t1)[t]+rem*(st[t]/tot if tot else 0.5) for t in (0,1)]
            if sm:
                pm=1/(1+math.exp(-(est[bt]-bid+0.5)/0.8)); v=pm*est[bt]+(1-pm)*(-bid-est[1-bt])
                return v if bt==root else -v
            ch=[0.0,0.0]
            if est[bt]>=bid: ch[bt]=est[bt]
            else: ch[bt],ch[1-bt]=-bid,est[1-bt]
            return ch[root]-ch[1-root]
        def play(hands,cur,t0,t1,trick,c):
            h=hands[cur]; i=h.index(c); nh=hands[:cur]+(h[:i]+h[i+1:],)+hands[cur+1:]; nt=trick+(c,)
            if len(nt)==4:
                w=winner(nt,(cur+1)&3)
                return (nh,w,t0+1,t1,()) if not w&1 else (nh,w,t0,t1+1,())
            return (nh,(cur+1)&3,t0,t1,nt)
        def legal(h,trick):
            if trick:
                led=trick[0]//13; f=[c for c in h if c//13==led]
                if f: return f
            return h
        def value(pos,depth,alpha,beta):
            nonlocal nodes,cuts
            if nodes>=maxn: raise Stop
            nodes+=1
            hands,cur,t0,t1,trick=pos
            if t0+t1==13: return term(t0,t1)
            if depth==0: return cutoff(*pos)
            key=(pos,depth); oa,ob=alpha,beta; e=table.get(key)
            if e is not None:
                v,b=e
                if b==0: return v
                if b==1: alpha=max(alpha,v)
                else: beta=min(beta,v)
                if alpha>=beta: return v
            mx=(cur&1)==root; v=-inf if mx else inf
            for c in sorted(legal(hands[cur],trick),key=O,reverse=True):
                ch=value(play(hands,cur,t0,t1,trick,c),depth-1,alpha,beta)
                if mx:
                    v=max(v,ch); alpha=max(alpha,v)
                else:
                    v=min(v,ch); beta=min(beta,v)
                if alpha>=beta: cuts+=1; break
            table[key]=(v,2 if v<=oa else 1 if v>=ob else 0)
            return v
        pos=(tuple(tuple(map(cid,h)) for h in state.hands),state.current_player,*state.team_tricks,tuple(cid(p.card) for p in state.current_trick))
        cards=tuple(sorted(state.legal_cards(),key=card_key)); kids=[play(*pos,cid(c)) for c in cards]
        values=tuple((c,cutoff(*k)) for c,k in zip(cards,kids)); done=0; rem=sum(map(len,state.hands)); lim=min(limits.depth or rem,rem); reason="depth"
        for d in range(1,lim+1):
            try: it=tuple((c,value(k,d-1,-inf,inf)) for c,k in zip(cards,kids))
            except Stop: reason="nodes"; break
            values=it; done=d
        exact=done==rem
        if exact: reason="solved"
        ch=max if team_of(state.current_player)==root else min
        b,v=ch(values,key=lambda e:e[1])
        return sa.SearchResult(b,v,values,done,nodes,cuts,exact,reason)
