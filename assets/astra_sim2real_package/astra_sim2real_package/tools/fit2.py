import os
import sys,json,pickle,time,numpy as np,cma,multiprocessing as mp,warnings;warnings.filterwarnings('ignore')
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from sea_drop import sim_drop_sea
from trot import replay
from bb import load
from trot_set import TRAIN as TR_ALL,TEST as TE_ALL
R=pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'realdrops.pkl'),'rb'))
DTR=R[0::2];DTE=R[1::2]
rng=np.random.RandomState(0)
TTR=[TR_ALL[i] for i in sorted(rng.choice(len(TR_ALL),int(sys.argv[2]) if len(sys.argv)>2 else 30,replace=False))]
NAMES=['lk1','lk2','lk3','c1','c2','c3','b','Jm1','Jm2','Jm3','fl1','fl3','lfk','fc','mu']
LO=np.array([np.log(80)]*3+[0.1]*3+[0.0]+[0.004]*3+[0.0,0.5]+[np.log(1e4),100,0.3])
HI=np.array([np.log(5000)]*3+[15]*3+[np.radians(1.5)]+[0.08]*3+[2.0,4.0]+[np.log(1e6),3000,1.2])
def P_of(x):
    v=LO+(HI-LO)*np.clip(x,0,1)
    return dict(k=list(np.exp(v[0:3])),c=list(v[3:6]),b=float(v[6]),Jm=list(v[7:10]),fl=(float(v[10]),0.2,float(v[11])),foot_k=float(np.exp(v[12])),foot_c=float(v[13]),mu=float(v[14]))
def realm(D): return dict(j3=np.nanmax(np.abs(D['tqw'][:,[2,5,8,11]])),j2=np.nanmax(np.abs(D['tqw'][:,[1,4,7,10]])),comp=D['comp'],defl=np.abs(np.degrees(D['qw']-D['qimp']))[:,[2,5,8,11]].max())
_DF={}
def getdf(s):
    if s not in _DF: _DF[s]=load(s)[0]
    return _DF[s]
def drop_err(P,Ds,dt=0.0005,T=0.25):
    E={'drop_knee_peak':[],'drop_thigh_peak':[],'drop_compression':[],'drop_knee_deflection':[]}
    for D in Ds:
        o=sim_drop_sea(D,P,dt=dt,T=T);r=realm(D)
        for k,kk in zip(E,['j3','j2','comp','defl']):
            v=o[kk];E[k].append(min(abs(v-r[kk])/r[kk],2.0) if np.isfinite(v) else 2.0)
    return E
def trot_err(P,Ws,dt=0.001,model_kw=None):
    E={'trot_roll':[],'trot_pitch':[],'trot_knee_peak':[],'trot_knee_trace':[],'trot_joint_deg':[]}
    for W in Ws:
        df=getdf(W['s'])
        kw=dict(P=P) if model_kw is None else model_kw
        o=replay(df,W,dt=dt,maxT=3.1,**kw)
        if o is None:
            for k in E: E[k].append(2.0 if k!='trot_joint_deg' else 5.0)
            continue
        E['trot_roll'].append(min(abs(o['roll_rms_sim']-o['roll_rms_real'])/o['roll_rms_real'],2))
        E['trot_pitch'].append(min(abs(o['pitch_rms_sim']-o['pitch_rms_real'])/o['pitch_rms_real'],2))
        E['trot_knee_peak'].append(min(abs(o['j3_peak_sim']-o['j3_peak_real'])/o['j3_peak_real'],2))
        E['trot_knee_trace'].append(min(o['j3_rms_err']/o['j3_rms_real'],2))
        E['trot_joint_deg'].append(o['q_rms_err_deg'])
    return E
def f(x):
    try:
        P=P_of(x);E=drop_err(P,DTR);E.update(trot_err(P,TTR))
        return float(np.mean([np.mean(v) for k,v in E.items() if k!='trot_joint_deg']))
    except Exception as e: return 5.0
if __name__=='__main__':
    gens=int(sys.argv[1])
    x0=np.full(15,0.5)
    try:
        old=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'sea_fit.json')))['P']
        def inv(v,i): return (v-LO[i])/(HI[i]-LO[i])
        x0=np.clip(np.array([inv(np.log(old['k'][0]),0),inv(np.log(old['k'][1]),1),inv(np.log(old['k'][2]),2),inv(0.5,3),inv(0.5,4),inv(0.5,5),inv(old['b'],6),inv(old['Jm'],7),inv(old['Jm'],8),inv(old['Jm'],9),inv(0.2,10),inv(2.0,11),inv(np.log(old['foot_k']),12),inv(old['foot_c'],13),inv(0.5,14)]),0.02,0.98)
    except Exception as e: print('x0 default',e)
    t=time.time();print('one eval',round(f(x0),3),round(time.time()-t,1),'s',flush=True)
    es=cma.CMAEvolutionStrategy(x0,0.2,{'bounds':[0,1],'popsize':14,'maxiter':gens,'seed':5,'verbose':-9})
    with mp.Pool(2) as pool:
        g=0
        while not es.stop():
            X=es.ask();F=pool.map(f,X);es.tell(X,F);g+=1
            print('gen',g,'best',round(es.result.fbest,4),'median',round(float(np.median(F)),4),round(time.time()-t),'s',flush=True)
            json.dump(dict(x=list(map(float,es.result.xbest)),f=float(es.result.fbest),gen=g),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fit2_progress.json'),'w'))
    P=P_of(es.result.xbest)
    json.dump(dict(P=P,x=list(map(float,es.result.xbest)),f=float(es.result.fbest),names=NAMES),open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fit2_result.json'),'w'),indent=1,default=float)
    print('DONE',json.dumps(P,default=float),flush=True)
