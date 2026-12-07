from drops import *;from sea import SEA
def sim_drop_sea(D,P,dt=0.00025,T=0.4,mu=0.5,cap=60.0):
    mu=P.get('mu',mu)
    m,qa,dof=model(timestep=dt,foot_friction=mu,frictionloss=P.get('fl',(0.2,0.2,2.0)))
    if P.get('foot_k'):
        for f in FEET: m.geom_solref[m.geom(f+'_foot_collision').id]=[-P['foot_k'],-P['foot_c']]
    d=mujoco.MjData(m);kp=D['kp']/TWO_PI;kd=D['kd']/TWO_PI
    d.qpos[3:7]=quat_rpy(D['ri'],D['pi_']);d.qpos[qa]=D['qimp'];d.qpos[2]=1.0;mujoco.mj_kinematics(m,d)
    zf=min(d.site(f).xpos[2] for f in FEET);d.qpos[2]+=-(zf-0.035)+0.002;d.qvel[2]=-9.81*D['tff'];mujoco.mj_forward(m,d)
    A=SEA(m,qa,dof,P['k'],P['c'],P['b'],P['Jm']);A.reset(d)
    # preload: settle spring with gravity-free assumption (free fall): spring unloaded
    every=int(round((1/150)/dt));H=[];TQ=[];TH=[];tt=[];imp=None
    for k in range(int(T/dt)):
        tau=np.clip(kp*(D['cmd']-A.th)-kd*A.w,-cap,cap)
        A.step(d,tau,dt)
        if imp is None and d.ncon>0: imp=k*dt
        if k%every==0:
            # encoder-based height: use motor angles (what the robot measures)
            qsave=d.qpos[qa].copy();d.qpos[qa]=A.th;mujoco.mj_kinematics(m,d);H.append(leg_height(m,d));d.qpos[qa]=qsave;mujoco.mj_kinematics(m,d)
            TQ.append(tau.copy());TH.append(A.th.copy());tt.append(k*dt)
    tt=np.array(tt)-(imp or 0);H=np.array(H);TQ=np.array(TQ);TH=np.array(TH)
    a=tt>=0;h0=H[a][0];h=H[a];i_min=np.argmin(h)
    return dict(tt=tt,TQ=TQ,TH=TH,comp=h0-h.min(),j3=np.abs(TQ[a][:,[2,5,8,11]]).max(),j2=np.abs(TQ[a][:,[1,4,7,10]]).max(),
                defl=np.abs(np.degrees(TH[a]-D['qimp']))[:,[2,5,8,11]].max())
