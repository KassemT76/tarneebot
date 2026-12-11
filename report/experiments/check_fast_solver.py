# =============================================================================
#  check_fast_solver.py  |  Checks fast_solver.py against the real solver
# -----------------------------------------------------------------------------
#  What lives here: solves random positions with both solvers and counts mismatches.
#  Who uses it:     run by hand; it must print 0 mismatches before trusting fast_solver.py.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
import os; os.environ["SLOW"]="1"
import tournament as exp, random, time
from tournament import *
from fast_solver import FastSolver
from tarneebot.agents.sampled_agent import UniformSampler
orig=sa.AlphaBetaSolver; n=0; to=tf=0; bad=0
for seed in range(40):
    g=Game(seed=seed,dealer=seed%4); r=RuleAgent(); rng=random.Random(seed)
    while not g.is_deal_over():
        p=g.current_player; o=g.observation_for(p)
        if o.phase==Phase.PLAY and len(o.legal_actions)>1 and rng.random()<.35:
            st=UniformSampler(o).sample(rng); L=SearchLimits(depth=rng.choice([1,2,3,4,5,8,None]),max_nodes=rng.choice([50,1000,1000,4000]))
            t=time.perf_counter(); a=orig().solve(st,L); m=time.perf_counter(); b=FastSolver().solve(st,L); tf+=time.perf_counter()-m; to+=m-t; n+=1; bad+=a!=b
        g.apply_action(p,r.choose_action(o))
print("positions",n,"mismatches",bad,"speedup %.1fx"%(to/tf))
