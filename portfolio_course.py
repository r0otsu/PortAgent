"""Course experiments 1 and 2: daily long-only target weights, next-open execution."""
import argparse
import hashlib
import os
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from stable_baselines3 import DDPG, PPO, TD3
from stockstats import StockDataFrame

from finrl.config import INDICATORS
from llm_target_weight_policy import LLMTargetWeightPolicy

POOLS = {
    "djia": "AAPL AXP BA CAT CSCO CVX DIS DOW GS HD IBM INTC JNJ JPM KO MCD MMM MRK MSFT NKE PFE PG RTX TRV UNH V VZ WBA WMT XOM",
    "six": "SPY QQQ GOOGL AMZN AAPL MSFT",
}
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
ALGORITHMS = {"ppo": PPO, "ddpg": DDPG, "td3": TD3}
INITIAL = 1_000_000
FEE = 0.001


def metrics(values: pd.Series) -> dict[str, float]:
    """Calculate the portfolio metrics used by Experiments 1--3."""
    values = values.astype(float).reset_index(drop=True)
    returns = values.pct_change().dropna()
    drawdown = values / values.cummax() - 1
    return {
        "final_value": float(values.iloc[-1]),
        "total_return": float(values.iloc[-1] / values.iloc[0] - 1),
        "annualized_return": float(
            (values.iloc[-1] / values.iloc[0]) ** (252 / max(len(values) - 1, 1)) - 1
        ),
        "annualized_volatility": float(returns.std() * np.sqrt(252)),
        "sharpe": float(np.sqrt(252) * returns.mean() / returns.std())
        if returns.std() else 0.0,
        "max_drawdown": float(drawdown.min()),
    }


def market(pool):
    names = POOLS[pool].split()
    source = ROOT / "Stock_price/modelscope/stock_prices.parquet"
    frame = pd.read_parquet(source, filters=[("symbol", "in", names),
        ("report_date", ">=", "2008-01-01"), ("report_date", "<=", "2020-09-23")])
    frame = frame.rename(columns={"report_date": "date", "symbol": "tic"})
    frame.date = pd.to_datetime(frame.date)
    fields = ["open", "high", "low", "close", "volume"]
    frame[fields] = frame[fields].astype(float)
    blocks = []
    for name, block in frame.groupby("tic"):
        block = block.sort_values("date").set_index("date")
        stock = StockDataFrame.retype(block[fields].copy())
        for col in INDICATORS:
            block[col] = stock[col].replace([np.inf, -np.inf], np.nan).ffill().fillna(0)
        blocks.append(block)
    panel = pd.concat(blocks).reset_index()
    dates = pd.DatetimeIndex(sorted(panel.date.unique()))
    cols = ["open", "close", *INDICATORS]
    cube = panel.set_index(["date","tic"])[cols].reindex(pd.MultiIndex.from_product([dates,names])).to_numpy().reshape(len(dates),len(names),len(cols))
    valid = dates >= "2009-01-01"
    dates, cube = dates[valid], cube[valid]
    for i,name in enumerate(names):
        present = np.isfinite(cube[:,i,0]) & (cube[:,i,0]>0)
        if not present.any() or not present[np.argmax(present):].all():
            raise ValueError(f"Missing trading-day prices for {name}")
        if not np.isfinite(cube[present,i]).all() or (cube[present,i,1]<=0).any():
            raise ValueError(f"Invalid fields for {name}")
        cube[~present,i] = 0
    return names, dates, cube


class MarketEnv(gym.Env):
    def __init__(self, cube):
        super().__init__()
        self.x = cube
        n = cube.shape[1]
        self.action_space = gym.spaces.Box(0, 1, (n,), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (1+n*(2+len(INDICATORS)),), np.float32)

    def observation(self):
        close = self.x[self.day,:,1]
        pos = self.shares * close / self.value
        return np.r_[self.cash/self.value,pos,self.x[self.day,:,1:].T.ravel()].astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.day, self.cash, self.value = 0, float(INITIAL), float(INITIAL)
        self.shares = np.zeros(self.x.shape[1])
        return self.observation(), {}

    def step(self, action):
        previous = self.value
        visible = self.x[self.day,:,1] > 0
        self.day += 1
        prices = self.x[self.day,:,0]
        if action is None:  # buy-and-hold after initial allocation
            delta = np.zeros_like(prices)
        else:
            w = np.clip(np.asarray(action,dtype=float),0,1)*visible
            w /= max(1., w.sum())
            nav = self.cash + self.shares @ prices
            target = np.floor(np.divide(nav*w, prices, out=np.zeros_like(w), where=prices>0))
            delta = target - self.shares
        sold = -np.minimum(delta,0)
        self.cash += sold @ prices * (1-FEE)
        buys = np.maximum(delta,0)
        required = buys @ prices * (1+FEE)
        if required > self.cash:
            buys = np.floor(buys * max(self.cash,0) / required)
        self.cash -= buys @ prices * (1+FEE)
        self.shares += buys-sold
        fee = (sold+buys) @ prices * FEE
        self.value = self.cash + self.shares @ self.x[self.day,:,1]
        return self.observation(), (self.value-previous)*1e-4, self.day==len(self.x)-1, False, {"fee":fee}


def minimum_variance(history):
    active = (history>0).all(axis=0)
    r = np.diff(np.log(history[:,active]),axis=0)
    cov = np.atleast_2d(np.cov(r,rowvar=False))*252
    n = active.sum()
    sol = minimize(lambda w:w@cov@w,np.ones(n)/n,jac=lambda w:2*cov@w,
                   bounds=[(0,1)]*n,constraints=[dict(type="eq",fun=lambda w:w.sum()-1)],tol=1e-9)
    if not sol.success:
        raise RuntimeError(sol.message)
    w = np.zeros(len(active))
    w[active] = sol.x
    return w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pool",choices=POOLS)
    p.add_argument("methods",nargs="+",choices=[*ALGORITHMS,"llm","equal","hold","minvar","index","summary"])
    p.add_argument("--steps",type=int,default=100000)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--output",type=Path)
    p.add_argument("--model", default=os.getenv("LLM_MODEL") or "deepseek-flash")
    p.add_argument("--index-csv",help="FRED DJIA CSV (date and level)")
    p.add_argument("--dry-run",action="store_true",help="Simulate the LLM with equal weights")
    args = p.parse_args()
    if args.output is None:
        # Keep the three experiments in separate, descriptive directories.
        if args.pool == "six":
            folder = "experiment3"
        elif "llm" in args.methods and args.model.startswith("kimi-"):
            folder = "experiment2_kimi"
        elif "llm" in args.methods and args.model.startswith("qwen"):
            folder = "experiment2_qwen"
        else:
            folder = "experiment1"
        args.output = RESULTS / folder
    names,dates,cube = market(args.pool)
    start = dates.searchsorted("2019-01-01")
    days = dates[start:]
    directory = args.output/args.pool
    directory.mkdir(exist_ok=True,parents=True)
    for method in args.methods:
        if method=="summary":
            files = sorted(directory.glob("*/metrics.csv"))
            files = [f for f in files if f.parent.name!="llm_dry"]
            if files:
                table = pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
                table.to_csv(directory/"comparison.csv",index=False)
                print(table.to_string(index=False))
            continue
        label = f"{method}_s{args.seed}_{args.steps}" if method in ALGORITHMS else method
        if method=="llm" and args.dry_run:
            label = "llm_dry"
        out = directory/label
        out.mkdir(exist_ok=True,parents=True)
        if (out/"metrics.csv").exists():
            print(f"Already complete: {out}",flush=True)
            continue
        if method=="index":
            url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DJIA&cosd=2019-01-01&coed=2020-09-23"
            index = pd.read_csv(args.index_csv or url,index_col=0,parse_dates=True)
            values = pd.to_numeric(index.iloc[:,0],errors="coerce").reindex(days)
            if values.isna().any() or (values<=0).any():
                raise ValueError("Incomplete DJIA benchmark series")
            nav = INITIAL*values/values.iloc[0]
            fees = 0.
        else:
            env = MarketEnv(cube[start:])
            obs,_ = env.reset()
            values, actions, fees = [env.value], [], 0.
            if method in ALGORITHMS:
                import torch
                torch.set_num_threads(1)
                kwargs = {"buffer_size":args.steps+1,"learning_starts":min(1000,args.steps//10)} if method!="ppo" else {"n_steps":min(2048,max(2,args.steps))}
                model = ALGORITHMS[method]("MlpPolicy",MarketEnv(cube[:start]),device="cpu",seed=args.seed,verbose=1,**kwargs)
                model.learn(args.steps)
                model.save(out/"model")
            if method=="llm":
                policy = LLMTargetWeightPolicy(names,model=args.model,dry_run=args.dry_run)
                print(f"Model: {policy.model_name} | Output: {out}", flush=True)
                cache = out/"responses.jsonl"
                cached = {}
                if cache.exists():
                    for line in cache.read_text().splitlines():
                        row=json.loads(line)
                        cached[row["date"]]=row
            for i,date in enumerate(days[:-1]):
                x = env.x[i]
                if method in ALGORITHMS:
                    w,_ = model.predict(obs,deterministic=True)
                elif method=="llm":
                    state = {"date":str(date.date()),"cash_weight":env.cash/env.value,"portfolio_value":env.value,
                             "assets":[{"ticker":n,"close":x[j,1],"available":bool(x[j,1]>0),"current_weight":env.shares[j]*x[j,1]/env.value,
                                        "indicators":dict(zip(INDICATORS,x[j,2:]))} for j,n in enumerate(names)]}
                    key = hashlib.sha256(json.dumps([policy.model_name,policy.base_url,state],sort_keys=True).encode()).hexdigest()
                    day = state["date"]
                    if day in cached:
                        row = cached[day]
                        if row["key"]!=key:
                            raise ValueError("Checkpoint mismatch. Use a separate --output directory.")
                        w,_,_ = policy.parse_response(row["raw"],row["usage"])
                    else:
                        print(f"[{i+1}/{len(days)-1}] {day}",flush=True)
                        t=time.monotonic()
                        w,raw,usage=policy.decide(state)
                        with cache.open("a") as f:
                            f.write(json.dumps(dict(date=day,key=key,model=policy.model_name,raw=raw,usage=usage,seconds=time.monotonic()-t))+"\n")
                elif method=="minvar":
                    w = minimum_variance(cube[start+i-252:start+i+1,:,1])
                else:
                    valid = x[:,1]>0
                    w = valid/valid.sum() if method=="equal" or i==0 else None
                actions.append(np.full(len(names),np.nan) if w is None else w)
                obs,_,_,_,info = env.step(w)
                fees += info["fee"]
                values.append(env.value)
            nav = pd.Series(values,index=days)
            pd.DataFrame(actions,index=days[:-1],columns=names).to_csv(out/"decisions.csv",index_label="decision_date")
        nav.rename("account_value").to_csv(out/"equity.csv",index_label="date")
        row = dict(strategy=label,assets=len(names),transaction_cost=fees,**metrics(nav))
        pd.DataFrame([row]).to_csv(out/"metrics.csv",index=False)
        print(row,flush=True)


if __name__=="__main__":
    main()

