"""Series-elastic actuator: motor (rotor inertia, PD on motor angle) -> spring k, damper c, backlash b -> joint."""
import numpy as np,mujoco
class SEA:
    def __init__(s,m,qa,dof,k,c,b,Jm,fric_m=None):
        s.m=m;s.qa=qa;s.dof=dof
        t=lambda v:np.array([v[i%3] for i in range(12)],float) if np.ndim(v) else np.full(12,float(v))
        s.k=t(k);s.c=t(c);s.hb=t(b)/2;s.Jm=t(Jm)
        for d in dof: m.dof_armature[d]=0.002     # link side keeps a little for stability; rotor lives in Jm
        s.th=None;s.w=None
    def reset(s,d):
        s.th=d.qpos[s.qa].copy();s.w=d.qvel[s.dof].copy()
    def step(s,d,tau_motor,dt):
        q=d.qpos[s.qa];qd=d.qvel[s.dof]
        dl=s.th-q;e=np.sign(dl)*np.maximum(np.abs(dl)-s.hb,0.0);eng=np.abs(dl)>s.hb
        ts=s.k*e+np.where(eng,s.c*(s.w-qd),0.0)
        d.qfrc_applied[s.dof]=ts
        mujoco.mj_step(s.m,d)
        s.w+=dt*(tau_motor-ts)/s.Jm;s.th+=dt*s.w
        return ts
