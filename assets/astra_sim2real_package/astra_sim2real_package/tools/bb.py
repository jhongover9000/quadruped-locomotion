import zipfile,io,re,json,numpy as np,pandas as pd,glob
import os
SS=os.environ.get('ASTRA_BLACKBOX_DIR','blackbox_sessions')   # folder with the session zips from astra_blackbox_all_part1-3.zip
CAL={j['moteus_id']:j for j in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','calibration','joint_calibration.json')))['joints']}
# their joint order: FR FL RR RL
THEIR_IDS=[11,12,13,21,22,23,41,42,43,31,32,33]
THEIR_SIGN=np.array([1,-1,1,-1,-1,1,1,-1,1,-1,-1,1],float)
THEIR_OFF=np.array([0,1.5707963,3.1415927]*4)
def path(s): return glob.glob(f'{SS}/blackbox_{s}*.zip')[0]
def load(s):
    zf=zipfile.ZipFile(path(s));names=sorted(zf.namelist())
    ctrl=[n for n in names if re.search(r'control(_\d+)?\.csv$',n)]
    df=pd.concat([pd.read_csv(io.BytesIO(zf.read(n)),low_memory=False) for n in ctrl],ignore_index=True)
    df=df.drop_duplicates('t_pi').sort_values('t_pi').reset_index(drop=True)
    ev=[]
    for n in names:
        if re.search(r'events(_\d+)?\.csv$',n): ev.append(pd.read_csv(io.BytesIO(zf.read(n))))
    ev=pd.concat(ev,ignore_index=True).sort_values('t_pi').reset_index(drop=True) if ev else None
    df.attrs['rezero']=rezero(df)
    return df,ev
def rezero(df):
    """Per-session correction for j1/j3 (mechanical zero at the seated power-on rest pose)."""
    out=np.zeros((len(df),12));ro=np.where((df.fase=='lettura').to_numpy())[0][:30]
    for k,m in enumerate(THEIR_IDS):
        c=CAL[m];out[:,k]=c['sign']*2*np.pi*pd.to_numeric(df[f'{m}_pos'],errors='coerce').to_numpy()+c['offset_rad']
    corr=np.zeros(12)
    if len(ro):
        med=np.median(out[ro],0)
        for k in range(12):
            if k%3!=1 and abs(med[k])>np.radians(3): corr[k]=-med[k]
    return corr
def q_urdf(df,col='pos'):
    out=np.zeros((len(df),12))
    for k,m in enumerate(THEIR_IDS):
        c=CAL[m];out[:,k]=c['sign']*2*np.pi*pd.to_numeric(df[f'{m}_{col}'],errors='coerce').to_numpy()+c['offset_rad']
    if 'rezero' in df.attrs: out=out+df.attrs['rezero']
    return out
def q_sim(qu): return THEIR_SIGN*(qu-THEIR_OFF)
def joint_col(df,col,scale=1.0):
    """per-joint value in their order and their sign convention (velocity, torque)."""
    out=np.zeros((len(df),12))
    for k,m in enumerate(THEIR_IDS):
        out[:,k]=THEIR_SIGN[k]*CAL[m]['sign']*pd.to_numeric(df[f'{m}_{col}'],errors='coerce').to_numpy()*scale
    return out
def imu(df):
    r=np.radians(((pd.to_numeric(df.imu_roll)-180+180)%360)-180)
    p=-np.radians(pd.to_numeric(df.imu_pitch));y=-np.radians(pd.to_numeric(df.imu_yaw))
    g=np.radians(df[['imu_gx','imu_gy','imu_gz']].apply(pd.to_numeric).to_numpy())
    return r.to_numpy(),p.to_numpy(),y.to_numpy(),g
