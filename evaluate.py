"""Score saved predictions offline. Labels never enter train.py."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument('--out', type=Path, default=root/'runs')
out = parser.parse_args().out.resolve()
y = np.unique(loadmat(root/'data/handwritten.mat', variable_names=['Y'])['Y'].ravel(),return_inverse=True)[1].ravel()
rows = []
for done in sorted(out.glob('s*/*/done.json')):
    info = json.loads(done.read_text(encoding='utf-8-sig'))
    path = done.parent
    for epoch in range(info['epoch']+1):
        with np.load(path/f'p{epoch:03}.npz') as f:
            for name in ('native','P','R'):
                pred = f[name].astype(int)
                assert pred.shape==y.shape and pred.min()>=0 and pred.max()<10
                table = np.bincount(y*10+pred,minlength=100).reshape(10,10)
                acc = table[linear_sum_assignment(-table)].sum()/len(y)
                rows.append(dict(seed=info['seed'],variant=info['arm'],epoch=epoch,output=name,
                                 ACC=100*acc,NMI=100*normalized_mutual_info_score(y,pred),
                                 ARI=100*adjusted_rand_score(y,pred),final=int(epoch==info['epoch'])))
                if rows[-1]['final']:
                    print(info['seed'],info['arm'],epoch,name,f'ACC={100*acc:.3f}%')
if not rows:
    raise SystemExit('No finished runs')
for filename, records in [('history.csv',rows),('final.csv',[r for r in rows if r['final']])]:
    with (out/filename).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(records)
