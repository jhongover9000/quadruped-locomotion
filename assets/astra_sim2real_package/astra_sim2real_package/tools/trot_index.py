import glob,os,re,json,numpy as np,warnings;warnings.filterwarnings('ignore')
from bb import *
rows=[]
for z in sorted(glob.glob(SS+'/*.zip')):
    s=os.path.basename(z)[9:-8]
    try: df,ev=load(s)
    except Exception as e: continue
    if ev is None: continue
    t=df.t_pi.to_numpy()
    for _,e in ev[ev.testo.str.startswith('Trotto finito')].iterrows():
        m=re.search(r'(\d+) passi, (.*?) (\d+) cm in (\d+) s',e.testo)
        if not m: continue
        dur=float(m.group(4));ta=e.t_pi-dur-0.6
        idx=np.where((t>=ta)&(t<=e.t_pi+0.3))[0]
        if len(idx)<50: continue
        # data gaps?
        gap=np.diff(t[idx]).max()
        rows.append(dict(s=s,t1=float(e.t_pi),dur=dur,dist=float(m.group(3)),kind=m.group(2),steps=int(m.group(1)),gap=float(gap),date=s[:10]))
json.dump(rows,open('trot_index.json','w'),indent=0)
import collections
print(len(rows),'trots;',len({r['s'] for r in rows}),'sessions; gap>0.1s:',sum(r['gap']>0.1 for r in rows))
print(collections.Counter(r['date'] for r in rows))
