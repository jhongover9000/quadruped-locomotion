import os
"""Held-out evaluation of three model versions against the real robot.
Drops: 26 drops not used in the fit. Trots: all trots from the test sessions (never used in the fit)."""
import sys,json,pickle,numpy as np,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import fit2 as F
from drops import sim_drop
P=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fit2_result.json')))['P']
def drop_rigid(Ds,cap,kps,mu):
    E={'drop_knee_peak':[],'drop_thigh_peak':[],'drop_compression':[],'drop_knee_deflection':[]}
    for D0 in Ds:
        D=dict(D0);D['cmax']=np.full(12,cap);o=sim_drop(D,at_impact=True,trace=True,T=0.4,kps=kps,mu=mu);r=F.realm(D)
        s=dict(j3=o['j3'],j2=o['j2'],comp=o['comp'],defl=np.abs(np.degrees(o['QQ']-D['qimp']))[:,[2,5,8,11]].max())
        for k,kk in zip(E,['j3','j2','comp','defl']): E[k].append(min(abs(s[kk]-r[kk])/r[kk],2.0))
    return E
out={}
cfgs={'as_is':dict(drop=lambda:drop_rigid(F.DTE,30,1.0,0.8),trot=dict(mu=0.8)),
      'simple_corrections':dict(drop=lambda:drop_rigid(F.DTE,60,0.75,0.5),trot=dict(mu=0.5,kps=0.75)),
      'corrections_plus_elastic':dict(drop=lambda:F.drop_err(P,F.DTE,dt=0.00025,T=0.4),trot=dict(P=P))}
for name,c in cfgs.items():
    E=c['drop']();E.update(F.trot_err(None,F.TE_ALL,dt=0.0005,model_kw=c['trot']))
    out[name]={k:dict(mean_err_pct=100*float(np.mean(v)) if k!='trot_joint_deg' else float(np.mean(v)),n=len(v)) for k,v in E.items()}
    print(name,{k:round(v['mean_err_pct'],1) for k,v in out[name].items()},flush=True)
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'eval_final.json'),'w'),indent=1)
