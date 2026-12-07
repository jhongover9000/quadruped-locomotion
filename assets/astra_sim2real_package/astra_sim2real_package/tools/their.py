import mujoco,numpy as np
import os
REPO=os.environ.get('ASTRA_RL_REPO','../quadruped-locomotion')   # your clone of the RL repository
JN=['FR_hip_joint','FR_thigh_joint','FR_calf_joint','FL_hip_joint','FL_thigh_joint','FL_calf_joint','RR_hip_joint','RR_thigh_joint','RR_calf_joint','RL_hip_joint','RL_thigh_joint','RL_calf_joint']
def model(disc_foot=False,floor=True,armature=None,frictionloss=None,timestep=0.0005,foot_friction=0.8,extra_mass=0.0):
    x=open(f'{REPO}/assets/robots/astra/mjcf/astra.xml').read()
    x=x.replace('meshdir="../meshes"',f'meshdir="{REPO}/assets/robots/astra/meshes"')
    import re
    x=re.sub(r'<mesh [^>]*/>','',x);x=re.sub(r'<geom class="visual"[^>]*/>','',x)
    if disc_foot:
        x=re.sub(r'<geom class="collision" name="(\w\w)_foot_collision" type="sphere" size="0.035" pos="0 0 -0.25" />',r'<geom class="collision" name="\1_foot_collision" type="cylinder" size="0.035 0.012" pos="0 0 -0.25" quat="0.7071068 0.7071068 0 0" />',x)
        assert x.count('type="cylinder" size="0.035 0.012"')==4
    if floor:
        x=x.replace('<worldbody>',f'<option timestep="{timestep}" integrator="implicitfast"/><worldbody><geom name="floor" type="plane" size="20 20 0.1" friction="{foot_friction} 0.005 0.0001"/>',1)
    m=mujoco.MjModel.from_xml_string(x)
    m.geom_friction[:,0]=foot_friction
    jid=[m.joint(n).id for n in JN];dof=[m.jnt_dofadr[j] for j in jid];qa=[m.jnt_qposadr[j] for j in jid]
    if armature is not None:
        for k,d in enumerate(dof): m.dof_armature[d]=armature[k%3] if np.ndim(armature) else armature
    if frictionloss is not None:
        for k,d in enumerate(dof): m.dof_frictionloss[d]=frictionloss[k%3]
    if extra_mass: m.body_mass[m.body('trunk').id]+=extra_mass
    return m,np.array(qa),np.array(dof)
def quat_rpy(r,p,y=0.0):
    cr,sr,cp,sp,cy,sy=np.cos(r/2),np.sin(r/2),np.cos(p/2),np.sin(p/2),np.cos(y/2),np.sin(y/2)
    return np.array([cr*cp*cy+sr*sp*sy, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy])
FEET=['FR','FL','RR','RL']
