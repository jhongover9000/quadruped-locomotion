import os
import json,numpy as np
rows=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'trot_index.json')))
BAD={'2026-12-02_15-05-32_run','2026-12-02_15-16-40_run','2026-12-02_18-17-26_run'}
seen=set();keep=[]
for r in sorted(rows,key=lambda r:r['s']):
    key=round(r['t1'],1)
    if key in seen or r['s'] in BAD or r['date']=='2026-11-20': continue
    if r['date']=='2026-11-21' and '17-3' in r['s'] or '17-5' in r['s'][11:]: continue
    seen.add(key);keep.append(r)
sess=sorted({r['s'] for r in keep})
train_s=set(sess[0::2]);test_s=set(sess[1::2])
TRAIN=[r for r in keep if r['s'] in train_s];TEST=[r for r in keep if r['s'] in test_s]
