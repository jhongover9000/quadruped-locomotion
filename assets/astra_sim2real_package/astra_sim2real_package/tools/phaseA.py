import os
from bb import *;from their import *
m,qa,dof=model();d=mujoco.MjData(m)
def feet_world(qs,r,p,yaw=0.0,flip_roll=1,flip_pitch=1):
    d.qpos[:]=0;d.qpos[2]=0;d.qpos[3:7]=quat_rpy(flip_roll*r,flip_pitch*p,yaw);d.qpos[qa]=qs;mujoco.mj_kinematics(m,d)
    return np.array([d.site(f).xpos.copy() for f in FEET])
res={}
for s in ['2026-12-02_19-59-14','2026-12-02_19-15-43','2026-12-01_14-33-12']:
    df,ev=load(s);qs=q_sim(q_urdf(df));r,p,y,g=imu(df)
    t=df.t_pi.to_numpy()
    shows=ev[ev.testo.str.startswith('Show: roll')].t_pi.to_numpy()
    for t0 in shows[:1]:
        idx=np.where((t>t0)&(t<t0+14))[0]
        out={}
        for name,fr,fp in [('as mapped',1,1),('roll sign flipped',-1,1),('pitch sign flipped',1,-1)]:
            F=np.array([feet_world(qs[i],r[i],p[i],0,fr,fp) for i in idx])
            z=F[:,:,2];spread=(z.max(1)-z.min(1))
            out[name]=(round(1000*np.percentile(spread,95),1))
        # gyro vs attitude derivative
        rr=np.unwrap(r[idx]);pp=p[idx];tt=t[idx]
        dr=np.gradient(rr,tt);dp=np.gradient(pp,tt)
        cr=np.corrcoef(dr,g[idx,0])[0,1];cp=np.corrcoef(dp,g[idx,1])[0,1]
        print(s,'Show 14 s: 95th pct foot-height spread (mm):',out,'| corr(droll/dt,gx)',round(cr,2),'corr(dpitch/dt,gy)',round(cp,2),
              '| roll range deg',np.degrees([rr.min(),rr.max()]).round(1),'pitch range',np.degrees([pp.min(),pp.max()]).round(1),flush=True)
        # joint-level ranges in show
        print('   q_sim range deg min',np.degrees(qs[idx].min(0)).round(0),'\n   max',np.degrees(qs[idx].max(0)).round(0))
