"""Quant11: leakage-aware cross-asset monthly forecast/backtest utilities.

Prices are user-supplied closes, not independently verified executable quotes.
Research prototype, not investment advice. Zero excess cash return and 10bp
one-way turnover cost are explicit simplified assumptions.
"""
from __future__ import annotations
from dataclasses import dataclass
from datetime import date
from pathlib import Path
import csv, math
import numpy as np

ASSETS=('XLY','BNO','CORN','IEF','USDCHF','GBPUSD','VIXY','PLD','BTCUSD','USDCAD','SLV')
N_ASSETS=len(ASSETS)
TRAIN_END='2022-05-20'
OPT_END='2024-07-10'
FINAL_END='2026-08-31'
COST_RATE=0.001

@dataclass
class Panel:
    dates:np.ndarray
    daily:np.ndarray
    prices:np.ndarray
    spy:np.ndarray
    rebalance_idx:np.ndarray
    start_dates:np.ndarray
    end_dates:np.ndarray
    X:np.ndarray
    Y:np.ndarray
    feature_names:tuple[str,...]


def load_prices(path):
    with open(path,newline='') as f:
        r=csv.DictReader(f)
        assert all(x in r.fieldnames for x in (*ASSETS,'SPY','date'))
        rows=list(r)
    dates=np.array([r['date'] for r in rows]); assert np.all(dates[1:]>dates[:-1])
    a=np.array([[float(row[k]) for k in ASSETS] for row in rows])
    spy=np.array([float(row['SPY']) for row in rows])
    assert np.isfinite(a).all() and np.all(a>0) and np.all(spy>0)
    return dates,a,spy


def build_panel(path,lookback=126):
    dates,prices,spy=load_prices(path)
    daily=prices[1:]/prices[:-1]-1
    # Month-end after sufficient lookback; split boundaries inserted explicitly.
    idx=[i for i in range(lookback,len(dates)-1) if dates[i][:7]!=dates[i+1][:7]]
    for special in (TRAIN_END, OPT_END):
        where=np.where(dates==special)[0]
        if len(where)!=1: raise ValueError(f'Missing exact rebalance cutoff {special}')
        idx.append(int(where[0]))
    idx.append(len(dates)-1)
    idx=sorted(set(idx))
    feat=[];targs=[];start=[];end=[];good_idx=[]
    names=('mom5','mom21','mom63','mom126','vol21','vol63','downvol63',
           'vol_ratio','maxdd126','mean_reversion21','beta_spy63','corr_spy63',
           'relative_mom63','spy_mom21','spy_vol63','trailing_skew63',
           *('asset_'+a for a in ASSETS))
    for t,u in zip(idx[:-1],idx[1:]):
        if u<=t or t<lookback or u>=len(dates):continue
        per=[];future=[]
        spr=np.diff(np.log(spy[t-63:t+1]))
        spvar=max(float(np.var(spr)),1e-10)
        spy_mom21=float(np.log(spy[t]/spy[t-21]));spy_vol63=float(np.std(spr)*np.sqrt(252))
        for j in range(N_ASSETS):
            close=prices[:,j]
            curr=np.diff(np.log(close[t-126:t+1]))
            r21=curr[-21:];r63=curr[-63:]
            dn=r63[r63<0]
            av=float(np.std(r63))*np.sqrt(252)
            v21=float(np.std(r21))*np.sqrt(252)
            corr=float(np.corrcoef(r63,spr)[0,1]) if np.std(r63)>1e-9 else 0.
            beta=float(np.cov(r63,spr)[0,1]/spvar)
            high=np.maximum.accumulate(close[t-125:t+1]); mdd=float(np.min(close[t-125:t+1]/high-1))
            skew=float(np.mean(((r63-r63.mean())/(r63.std()+1e-8))**3))
            x=[*(np.log(close[t]/close[t-h]) for h in (5,21,63,126)),
               v21,av,float(np.std(dn)*np.sqrt(252)) if len(dn)>1 else 0.,
               v21/(av+1e-5),mdd,float(close[t]/close[t-21]-1),
               np.clip(beta,-8,8),np.clip(corr,-1,1),
               np.log(close[t]/close[t-63])-np.log(spy[t]/spy[t-63]),
               spy_mom21,spy_vol63,np.clip(skew,-5,5),
               *[float(z==j) for z in range(N_ASSETS)]]
            # Only prices strictly after rebalance date are targets.
            realized=np.diff(np.log(close[t:u+1]))
            ret=float(close[u]/close[t]-1)
            vol=float(np.std(realized,ddof=1)*np.sqrt(252)) if len(realized)>1 else 0.
            shp=float(np.mean(realized)/(np.std(realized,ddof=1)+1e-6)*np.sqrt(252)) if len(realized)>1 else 0.
            per.append(x);future.append([ret,vol,np.clip(shp,-6,6)])
        feat.extend(per);targs.extend(future);start.append(dates[t]);end.append(dates[u]);good_idx.append(t)
    X=np.asarray(feat,float);Y=np.asarray(targs,float)
    assert X.shape[1]==len(names) and len(X)==len(start)*N_ASSETS
    assert np.isfinite(X).all() and np.isfinite(Y).all()
    # Row ordering is chronological, then all 11 assets per date; required for guarded search.
    return Panel(dates,daily,prices,spy,np.array(good_idx,dtype=int),
                 np.array(start),np.array(end),X,Y,names)


def partition(panel,phase):
    starts=panel.start_dates;ends=panel.end_dates
    if phase=='train': mask=ends<=TRAIN_END
    elif phase=='optimizer': mask=(starts>=TRAIN_END)&(ends<=OPT_END)
    elif phase=='train_opt':mask=ends<=OPT_END
    elif phase=='test':mask=starts>=OPT_END
    else:raise ValueError(phase)
    period_idx=np.flatnonzero(mask)
    row_idx=(period_idx[:,None]*N_ASSETS+np.arange(N_ASSETS)).ravel()
    if len(period_idx)==0:raise ValueError('Empty temporal phase')
    return row_idx,period_idx


def clip_weights(unnorm,cap=.35):
    """Project positive scores on simplex with an upper-bound, deterministically."""
    p=np.maximum(np.asarray(unnorm,float),1e-12)
    if len(p)*cap<1-1e-12:raise ValueError('Infeasible cap')
    remain=np.ones(len(p),bool);w=np.zeros(len(p))
    for _ in range(len(p)+1):
        residual=1-w.sum()
        vals=p[remain]/p[remain].sum()*residual
        overflow=vals>cap+1e-12
        if not overflow.any():w[remain]=vals;break
        inds=np.flatnonzero(remain);w[inds[overflow]]=cap;remain[inds[overflow]]=False
    if abs(w.sum()-1)>1e-8:raise AssertionError('Weight cap projector failed')
    return w


def predict_to_weights(P,config,previous=None):
    """Each P contains *predicted* forward [return, annual volatility, Sharpe]."""
    temp,alpha,cap=config
    mu=np.clip(P[:,0],-.35,.35)
    vol=np.clip(P[:,1],.035,1.8)
    sharp=np.clip(P[:,2],-3,3)
    utility=mu-0.20*vol/np.sqrt(12)+0.006*sharp
    raw=np.exp(np.clip((utility-utility.max())/temp,-30,0))
    w=clip_weights(raw,cap)
    w=alpha*w+(1-alpha)*np.ones(len(w))/len(w)
    # cash-free, long-only full invested; alpha blends with equal weight.
    return w


def backtest(panel,period_idx,forecasts=None,config=None,rate=COST_RATE):
    if forecasts is not None and len(forecasts)!=len(period_idx)*N_ASSETS:
        raise ValueError('Expected one forecast per asset and period')
    day=[];results=[];weights_log=[];wprev=np.ones(N_ASSETS)/N_ASSETS;turnover=0.
    for i,p in enumerate(period_idx):
        start=panel.rebalance_idx[p]
        end=int(np.where(panel.dates==panel.end_dates[p])[0][0])
        if forecasts is None:target=np.ones(N_ASSETS)/N_ASSETS
        else:target=predict_to_weights(forecasts[i*N_ASSETS:(i+1)*N_ASSETS],config)
        turnover_i=float(np.abs(target-wprev).sum())
        cost=rate*turnover_i
        w=target.copy()
        for d in range(start+1,end+1):
            r=panel.prices[d]/panel.prices[d-1]-1
            gross=float(w@r)
            net=gross-(cost if d==start+1 else 0)
            day.append((panel.dates[d],net))
            w=w*(1+r)/(1+gross)
        wprev=w
        turnover+=turnover_i
        weights_log.append((panel.start_dates[p],*target))
        results.append((panel.start_dates[p],panel.end_dates[p],turnover_i,cost))
    return np.asarray(day,dtype=object),weights_log,results


def metrics(day):
    daily=np.array([x[1] for x in day],float)
    if len(daily)<2:return {}
    eq=np.cumprod(1+daily)
    if not np.isfinite(eq).all(): raise ValueError('Nonfinite equity')
    vol=float(np.std(daily,ddof=1)*np.sqrt(252))
    sharpe=float(np.mean(daily)*252/vol) if vol>1e-10 else 0.
    yrs=len(daily)/252
    return dict(n_days=len(daily),cagr=float(eq[-1]**(1/yrs)-1),
                annual_vol=vol,sharpe=sharpe,total_return=float(eq[-1]-1),
                max_dd=float(np.min(eq/np.maximum.accumulate(np.r_[1.,eq])[1:]-1)))


def sharpen_ci(a,b,blocks=3,rep=700,seed=42):
    """Paired monthly block-bootstrap of Sharpe differences; rough, not iid p-value."""
    rng=np.random.default_rng(seed)
    if not np.array_equal(a[:,0],b[:,0]):raise ValueError('Unaligned daily returns')
    yearmonth=np.array([d[:7] for d in a[:,0]]);months=list(dict.fromkeys(yearmonth))
    aa=np.array([a[yearmonth==m,1].astype(float) for m in months],dtype=object)
    bb=np.array([b[yearmonth==m,1].astype(float) for m in months],dtype=object)
    delta=[]
    for _ in range(rep):
        chosen=[]
        while len(chosen)<len(months):
            j=int(rng.integers(0,len(months)))
            chosen.extend([(j+k)%len(months) for k in range(blocks)])
        chosen=chosen[:len(months)]
        x=np.concatenate([aa[j] for j in chosen]);y=np.concatenate([bb[j] for j in chosen])
        def sh(z):return np.mean(z)/max(np.std(z,ddof=1),1e-10)*np.sqrt(252)
        delta.append(sh(x)-sh(y))
    return np.percentile(delta,[2.5,50,97.5]).tolist()
