"""Few-shot local anchoring: k observations of a new study fix its offset (run from scripts/)."""
import sys; sys.path.insert(0,'.')
from common import *; from drxgb import DRXGB; from vcboost import fe_prior
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMRegressor
df=load_data(); Xn=design_matrix(df,drop_n=True).values; X=design_matrix(df).values; y=df.logE.values; ln=df.logN.values; g=df.study.values
def run(cfg,tr,te):
    if cfg=='LightGBM':
        m=LGBMRegressor(n_estimators=700,learning_rate=0.03,num_leaves=24,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,min_child_samples=10,reg_lambda=2,verbose=-1,n_jobs=2).fit(X[tr],y[tr]); return te,m.predict(X[te])
    b0,_=fe_prior(df.iloc[tr]); m=DRXGB(b0=b0,nthread=2).fit(Xn[tr],ln[tr],y[tr]); return te,m.predict(Xn[te],ln[te])
rng=np.random.default_rng(0)
KS=[0,1,2,3,4,5]
rows=[]
for cfg in ['LightGBM','DR-XGB']:
    for s in range(3):
        out=Parallel(n_jobs=4)(delayed(run)(cfg,tr,te) for tr,te in group_kfold(g,10,s))
        oof=np.zeros(len(y))
        for te,p in out: oof[te]=p
        # few-shot: studies with >=6 rows; anchors drawn at random (20 draws); score rows not used as anchors
        for k in KS:
            for d in range(20):
                yt,pt=[],[]
                for st,idx in pd.Series(np.arange(len(y))).groupby(g):
                    idx=idx.values
                    if len(idx)<6: continue
                    anc=rng.choice(idx,k,replace=False) if k>0 else np.array([],int)
                    rest=np.setdiff1d(idx,anc)
                    off=np.mean(y[anc]-oof[anc]) if k>0 else 0.0
                    yt.append(y[rest]); pt.append(oof[rest]+off)
                rows.append({'model':cfg,'seed':s,'draw':d,'k':k,'R2':metrics(np.concatenate(yt),np.concatenate(pt))['R2']})
R=pd.DataFrame(rows)
R.to_csv('../results/fewshot_anchor.csv',index=False)
print(R.groupby(['model','k']).R2.agg(['mean','std']).round(3).unstack(0).to_string())
