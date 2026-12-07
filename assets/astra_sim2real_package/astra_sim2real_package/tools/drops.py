import json,numpy as np,pandas as pd,mujoco,sys
from bb import *;from their import *
TWO_PI=2*np.pi
def real_drops(sessions,profiles=('A','B','C','D')):
    out=[]
    for s in sessions:
        df,ev=load(s);t=df.t_pi.to_numpy()
        qs=q_sim(q_urdf(df));cmd=q_sim(q_urdf(df,'cmd_pos'))
        cmax=np.stack([pd.to_numeric(df[f'{m}_cmd_coppia_max'],errors='coerce').to_numpy() for m in THEIR_IDS],1)
        r,p,y,g=imu(df)
        for _,e in ev[(ev.tipo=='caduta')&ev.testo.str.startswith('{')].iterrows():
            j=json.loads(e.testo)
            if j['profilo'] not in profiles: continue
            # impact ~ JSON time minus analysis window; find release: last sample before impact where body still held
            tj=e.t_pi
            w=np.where((t>tj-3.0)&(t<tj))[0]
            # impact: first big rise of knee torque magnitude in window
            tq3=np.abs(joint_col(df.iloc[w],'torque')[:,[2,5,8,11]]).max(1)
            k=np.argmax(tq3>tq3[:5].mean()+8) if (tq3>tq3[:5].mean()+8).any() else None
            if k is None: continue
            iimp=w[k];irel=max(w[0],iimp-int(round(j['caduta_s']/0.015))-2)
            out.append(dict(s=s,n=j['n'],prof=j['profilo'],kp=j['kp'],kd=j['kd'],h=j['altezza_mm'],tff=j['caduta_s'],
                comp=j['schiacciamento_mm'],reb=j['rimbalzo_mm'],j3=j['j3_max'],j2=j['j2_max'],j1=j.get('j1_max'),
                gmax=j['g_max'],settle=j['assesta_s'],q0=qs[irel],cmd=cmd[irel],cmax=np.nan_to_num(cmax[irel],nan=30.0),r=r[irel],p=p[irel],ri=r[iimp-1],pi_=p[iimp-1],iimp=iimp,irel=irel,
                qimp=qs[iimp-1],tqw=joint_col(df.iloc[iimp-2:iimp+30],'torque'),qw=qs[iimp-2:iimp+30],tw=t[iimp-2:iimp+30]-t[iimp]))
    return out
def leg_height(m,d):
    R=d.xmat[m.body('trunk').id].reshape(3,3);o=d.xpos[m.body('trunk').id]
    return -np.mean([(R.T@(d.site(f).xpos-o))[2] for f in FEET])*1000
def sim_drop(D,armature=0.015,fl=(0.2,0.2,2.0),solref=None,dt=0.00025,T=0.6,damping=0.0,mu=0.8,at_impact=False,trace=False,kps=1.0):
    m,qa,dof=model(armature=armature,frictionloss=fl,timestep=dt,foot_friction=mu)
    if solref is not None:
        for gi in range(m.ngeom): m.geom_solref[gi]=solref
    if damping:
        for k,dd in enumerate(dof): m.dof_damping[dd]=damping[k%3] if np.ndim(damping) else damping
    d=mujoco.MjData(m)
    kp=kps*D['kp']/TWO_PI;kd=D['kd']/TWO_PI
    if at_impact:
        d.qpos[3:7]=quat_rpy(D['ri'],D['pi_']);d.qpos[qa]=D['qimp'];d.qpos[2]=1.0;mujoco.mj_kinematics(m,d)
        zf=min(d.site(f).xpos[2] for f in FEET);d.qpos[2]+=-(zf-0.035)+0.002
        d.qvel[2]=-9.81*D['tff']
    else:
        d.qpos[3:7]=quat_rpy(D['r'],D['p']);d.qpos[qa]=D['q0'];d.qpos[2]=1.0;mujoco.mj_kinematics(m,d)
        zf=min(d.site(f).xpos[2] for f in FEET);d.qpos[2]+=-(zf-0.035)+D['h']/1000.0
    mujoco.mj_forward(m,d)
    tgt=D['cmd'];cm=D['cmax']
    H=[];TQ=[];tt=[];QQ=[];TS=[];imp=None;h0=None;every=int(round((1/150)/dt))
    for k in range(int((T+D['tff']+0.05)/dt)):
        q=d.qpos[qa];qd=d.qvel[dof]
        tau=np.clip(kp*(tgt-q)-kd*qd,-cm,cm);d.ctrl[:]=0;d.qfrc_applied[dof]=tau
        mujoco.mj_step(m,d)
        if imp is None and d.ncon>0:
            imp=k*dt;h0=np.mean(H[-5:]) if H else leg_height(m,d)
        if k%every==0:
            H.append(leg_height(m,d));TQ.append(np.abs(tau));tt.append(k*dt)
            if trace: QQ.append(d.qpos[qa].copy());TS.append(tau.copy())
    tt=np.array(tt);H=np.array(H);TQ=np.array(TQ)
    a=tt>=imp;a2=a&(tt<=imp+0.5)
    h=H[a2];i_min=np.argmin(h);h_fin=h[tt[a2]>tt[a2][-1]-0.2].mean()
    reb=h[i_min:].max()-h_fin
    set_=0.0
    for ti,x in zip(tt[a2]-imp,h):
        if abs(x-h_fin)>2.0: set_=ti
    extra=dict(tt=tt-imp,QQ=np.array(QQ),TS=np.array(TS)) if trace else {}
    return dict(**extra,comp=h0-h.min(),reb=reb,j3=TQ[a2][:,[2,5,8,11]].max(),j2=TQ[a2][:,[1,4,7,10]].max(),j1=TQ[a2][:,[0,3,6,9]].max(),settle=set_)
