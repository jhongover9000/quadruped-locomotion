from bb import *;from their import *
import re,sys
TWO_PI=2*np.pi
KP=2000/TWO_PI;KD=45/TWO_PI
def windows(s):
    df,ev=load(s);out=[]
    for _,e in ev[ev.testo.str.startswith('Trotto finito')].iterrows():
        m=re.search(r'(\d+) passi, (.*?) (\d+) cm in (\d+) s',e.testo)
        if not m: continue
        out.append(dict(t1=e.t_pi,dur=float(m.group(4)),dist=float(m.group(3)),kind=m.group(2),steps=int(m.group(1)),txt=e.testo[:60]))
    return df,ev,out
def replay(df,W,armature=0.015,mu=0.8,use_ff=True,dt=0.0005,pre=0.6,clipT=None,disc_foot=False,kps=1.0,P=None,maxT=None):
    t=df.t_pi.to_numpy()
    # start: find movement start before t1-dur; take 'pre' s before
    ta=W['t1']-W['dur']-pre;tb=W['t1']+0.3 if maxT is None else min(W['t1']+0.3,ta+maxT)
    idx=np.where((t>=ta)&(t<=tb))[0]
    if len(idx)<20: return None
    qs=q_sim(q_urdf(df));cm=q_sim(q_urdf(df,'cmd_pos'));vel=joint_col(df,'vel',TWO_PI);tq=joint_col(df,'torque')
    cmax=np.stack([pd.to_numeric(df[f'{m}_cmd_coppia_max'],errors='coerce').to_numpy() for m in THEIR_IDS],1)
    r,p,y,g=imu(df)
    # residual feedforward actually applied by the controller (ff + kd*vff), from real data
    res=tq-(KP*(cm-qs)-KD*vel)
    cm=pd.DataFrame(cm).ffill().bfill().to_numpy();res=np.nan_to_num(res)
    if np.isnan(cm[idx]).any() or np.isnan(qs[idx]).any(): return None
    if P: mu=P.get('mu',mu)
    m,qa,dof=model(disc_foot=disc_foot,armature=armature,timestep=dt,foot_friction=mu,frictionloss=(P.get('fl',(0.2,0.2,2.0)) if P else (0.2,0.2,2.0)))
    if P and P.get('foot_k'):
        for f in FEET: m.geom_solref[m.geom(f+'_foot_collision').id]=[-P['foot_k'],-P['foot_c']]
    d=mujoco.MjData(m)
    i0=idx[0];d.qpos[3:7]=quat_rpy(r[i0],p[i0]);d.qpos[qa]=qs[i0];d.qpos[2]=1;mujoco.mj_kinematics(m,d)
    zf=min(d.site(f).xpos[2] for f in FEET);d.qpos[2]+=-(zf-0.035)
    mujoco.mj_forward(m,d)
    A=None
    if P:
        from sea import SEA
        A=SEA(m,qa,dof,P['k'],P['c'],P['b'],P['Jm']);A.reset(d)
    # settle 0.3 s holding first command
    T=t[idx]-t[i0];CM=cm[idx];RES=res[idx];CMX=np.nan_to_num(cmax[idx],nan=60.0)
    if clipT: CMX=np.minimum(CMX,clipT)
    sim=[];x0=None
    for k in range(int((0.3+T[-1])/dt)):
        tt=k*dt-0.3
        if tt<0: c=CM[0];ff=RES[0] if use_ff else 0;cx=CMX[0]
        else:
            j=min(np.searchsorted(T,tt),len(T)-1);c=CM[max(j-1,0)];ff=RES[max(j-1,0)] if use_ff else 0;cx=CMX[max(j-1,0)]
        if A is None:
            q=d.qpos[qa];qd=d.qvel[dof]
            tau=np.clip(kps*KP*(c-q)-KD*qd+ff,-cx,cx);d.qfrc_applied[dof]=tau;mujoco.mj_step(m,d)
        else:
            tau=np.clip(KP*(c-A.th)-KD*A.w+ff,-cx,cx);A.step(d,tau,dt)
        if tt>=0 and (k%int(round(0.005/dt))==0):
            R=d.xmat[1].reshape(3,3);rr=np.arctan2(R[2,1],R[2,2]);pp=-np.arcsin(R[2,0]);yy=np.arctan2(R[1,0],R[0,0])
            sim.append([tt,d.qpos[0],d.qpos[1],rr,pp,yy]+list(tau)+list(d.qpos[qa] if A is None else A.th))
    S=np.array(sim)
    # compare at real sample times
    Ti=np.searchsorted(S[:,0],T).clip(0,len(S)-1)
    real=dict(T=T,roll=r[idx],pitch=p[idx],yaw=np.unwrap(y[idx]),tq=tq[idx],q=qs[idx])
    simr=dict(roll=S[Ti,3],pitch=S[Ti,4],yaw=np.unwrap(S[Ti,5]),tq=S[Ti,6:18],q=S[Ti,18:30],x=S[:,1],y=S[:,2])
    dist=np.hypot(S[-1,1]-S[0,1],S[-1,2]-S[0,2])*100
    if not np.isfinite(S).all(): return None
    rp=lambda a:np.degrees(np.sqrt(np.mean(a**2)))
    J3=[2,5,8,11];J2=[1,4,7,10];J1=[0,3,6,9]
    return dict(dist_sim=dist,dist_real=W['dist'],
        roll_rms_real=rp(real['roll']-real['roll'].mean()),roll_rms_sim=rp(simr['roll']-simr['roll'].mean()),
        pitch_rms_real=rp(real['pitch']-real['pitch'].mean()),pitch_rms_sim=rp(simr['pitch']-simr['pitch'].mean()),
        yaw_real=np.degrees(real['yaw'][-1]-real['yaw'][0]),yaw_sim=np.degrees(simr['yaw'][-1]-simr['yaw'][0]),
        j3_peak_real=np.abs(real['tq'][:,J3]).max(),j3_peak_sim=np.abs(simr['tq'][:,J3]).max(),
        j3_rms_err=np.sqrt(np.mean((real['tq'][:,J3]-simr['tq'][:,J3])**2)),j2_rms_err=np.sqrt(np.mean((real['tq'][:,J2]-simr['tq'][:,J2])**2)),
        j1_rms_err=np.sqrt(np.mean((real['tq'][:,J1]-simr['tq'][:,J1])**2)),
        j3_rms_real=np.sqrt(np.mean(real['tq'][:,J3]**2)),
        q_rms_err_deg=np.degrees(np.sqrt(np.mean((real['q']-simr['q'])**2))))
if __name__=='__main__':
    s=sys.argv[1];df,ev,Ws=windows(s)
    for W in Ws[:int(sys.argv[2]) if len(sys.argv)>2 else 3]:
        o=replay(df,W)
        print(W['txt']);print({k:round(float(v),1) for k,v in o.items()},flush=True)
