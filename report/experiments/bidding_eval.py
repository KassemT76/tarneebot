# =============================================================================
#  bidding_eval.py  |  Bidding model evaluation (Figure 4)
# -----------------------------------------------------------------------------
#  What lives here: cross-validated error of four trick predictors and the learning curve.
#  Who uses it:     run by hand; needs numpy; writes results/bid.json.
#  Why separate:    report analysis only; the game and agents never import it.
#  Run from this folder, e.g. cd report/experiments, then python <script>.py
# =============================================================================
"""Bidding model study: CV with baselines, learning curve, residuals. Writes bid.json."""
import sys,os,json,random,hashlib; HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,"..",".."))
RESULTS=os.path.join(HERE,"results")
import numpy as np
from multiprocessing import Pool
from tarneebot.experiments.train_bidding import load_dataset, fit_ridge, predict_ridge
from tarneebot.game.cards import SUITS, deal_cards
from tarneebot.game.engine import Game, deal_identity
from tarneebot.game.rules import minimum_contract, team_of
from tarneebot.agents.bidding_features import FEATURE_COLUMNS, hand_features
from tarneebot.agents.rule_agent import RuleAgent
from tarneebot.experiments.simulate import play_deal, start_contract
from pathlib import Path
def gen(seed):
    hands=deal_cards(random.Random(seed)); X=[];y=[];b=[];r=RuleAgent()
    for bidder in range(4):
        for t in SUITS:
            f=hand_features(hands[bidder],t); g=Game(seed,hands=hands); start_contract(g,bidder,minimum_contract(f["trump_count"]),t); play_deal(g,(RuleAgent(),)*4)
            X.append([float(t==s) for s in SUITS]+[float(f[k]) for k in FEATURE_COLUMNS]); y.append(g.team_tricks[team_of(bidder)]); b.append(r.estimate_tricks(hands[bidder],t))
    return X,y,b
def met(y,p): e=np.abs(y-p); return dict(mae=float(e.mean()),w1=float((e<=1).mean()),r2=float(1-((y-p)**2).sum()/((y-y.mean())**2).sum()))
if __name__=="__main__":
    out={}
    X,y,folds,b=load_dataset(Path(HERE)/".."/".."/"data"/"week2_bidding.csv"); print("n",len(y),"ymean",y.mean(),"sd",y.std(),"X",X.shape, "folds",np.bincount(folds.astype(int)))
    def cv(fn):
        p=np.empty(len(y))
        for f in np.unique(folds): te=folds==f; p[te]=fn(X[~te],y[~te],b[~te],X[te],b[te])
        return p
    P=dict(rule=b, mean=cv(lambda a,t,bb,q,qq: np.full(len(qq),t.mean())),
       recal=cv(lambda a,t,bb,q,qq: np.polyval(np.polyfit(bb,t,1),qq)), ridge=cv(lambda a,t,bb,q,qq: predict_ridge(a,t,q,10.0)))
    out["cv"]={k:met(y,v) for k,v in P.items()}; out["bias_rule"]=float((b-y).mean())
    for k,v in out["cv"].items(): print(k,v)
    print("rule bias",out["bias_rule"])
    # cluster bootstrap over base deals, rule minus ridge MAE
    import csv; gid=[r["base_deal_id"] for r in csv.DictReader(open(Path(HERE)/".."/".."/"data"/"week2_bidding.csv"))]; G={}
    for i,g in enumerate(gid): G.setdefault(g,[]).append(i)
    keys=list(G); rng=np.random.default_rng(3106); d={k:np.abs(y-P["rule"])-np.abs(y-P["ridge"]) for k in [0]}[0]; d2=np.abs(y-P["mean"])-np.abs(y-P["ridge"]); d3=np.abs(y-P["recal"])-np.abs(y-P["ridge"])
    for nm,dd in (("rule-ridge",d),("mean-ridge",d2),("recal-ridge",d3)):
        bs=[dd[np.concatenate([G[keys[j]] for j in rng.integers(0,len(keys),len(keys))])].mean() for _ in range(5000)]
        out["ci_"+nm]=[float(dd.mean()),*map(float,np.percentile(bs,[2.5,97.5]))]; print(nm,out["ci_"+nm])
    out["pred_range"]=[float(P["ridge"].min()),float(P["ridge"].max()),float((P["ridge"]>=7).mean())]; print("ridge pred range",out["pred_range"])
    # learning curve: big train pool, fixed big test set
    with Pool(int(os.environ.get("W","6"))) as pool: D=pool.map(gen,range(7_000_000,7_000_000+2500),chunksize=20)
    XX=np.array([d[0] for d in D]); YY=np.array([d[1] for d in D],float); BB=np.array([d[2] for d in D]); te=slice(2000,2500)
    tx,ty,tb=XX[te].reshape(-1,18),YY[te].ravel(),BB[te].ravel(); out["test"]={"rule":met(ty,tb),"mean":met(ty,np.full(len(ty),ty.mean()))}
    mdl=json.load(open(Path(HERE)/".."/".."/"tarneebot"/"agents"/"ridge_model.json")); p=np.clip(mdl["intercept"]+((tx-np.array(mdl["mean"]))/np.array(mdl["scale"]))@np.array(mdl["coefficients"]),0,13); out["test"]["bundled"]=met(ty,p)
    print(out["test"]); out["curve"]={}
    for n in (10,25,50,100,250,500,1000,2000):
        ms=[]
        for rep in range(5 if n<2000 else 1):
            idx=np.random.default_rng(rep).choice(2000,n,replace=False); ms.append(met(ty,predict_ridge(XX[idx].reshape(-1,18),YY[idx].ravel(),tx,10.0)))
        out["curve"][n]={k:float(np.mean([m[k] for m in ms])) for k in ms[0]}; print(n,out["curve"][n])
    idx=np.arange(2000); q=predict_ridge(XX[idx].reshape(-1,18),YY[idx].ravel(),tx,10.0)
    out["scatter"]={"y":ty.tolist(),"rule":tb.tolist(),"ridge":q.tolist(),"bundled":p.tolist()}
    out["trump_len"]={int(k):[float(ty[tx[:,4+11]==k].mean()),int((tx[:,4+11]==k).sum())] for k in np.unique(tx[:,4+11])}; print(out["trump_len"])
    json.dump(out,open(os.path.join(HERE,"results","bid.json"),"w"))
