"""Equal-budget restart experiment on held-out Diabetes responses."""
import csv
from pathlib import Path
import numpy as np
from sklearn.datasets import load_diabetes

x, y = load_diabetes(return_X_y=True, scaled=False)
rows = []
for seed in range(20):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    train, test = perm[:352], perm[352:]
    mean, scale = x[train].mean(0), x[train].std(0)
    z = (x - mean) / scale
    target = y - y[train].mean()
    v = np.linalg.eigh(z[train].T @ z[train])[1][:, -1]
    order = np.argsort((z[train] @ v)**2, kind="stable")
    batches = train[order].reshape(2, 176)
    h = np.stack([z[b].T @ z[b]/len(b)+.1*np.eye(10) for b in batches])
    g = np.stack([z[b].T @ target[b]/len(b) for b in batches])
    alternating = np.tile([0,1],128)
    shuffled = alternating.reshape(-1,2).copy()
    shuffled[rng.integers(2,size=128).astype(bool)] = [1,0]
    shuffled = shuffled.ravel()
    initial_rmse = np.sqrt(np.mean(target[test]**2))
    for fraction in [.30,.50,.70]:
        eta = 3.8*fraction/np.linalg.eigvalsh(h).max()
        matrices = [np.block([[1.9*np.eye(10)-eta*a,-.9*np.eye(10)],[np.eye(10),np.zeros((10,10))]]) for a in h]
        product = (matrices[1] @ matrices[0]) @ (matrices[1] @ matrices[0])
        trigger = np.linalg.norm(product,2)>2
        for mode in ['Fixed','Shuffle','Periodic','Product','GD']:
            sequence = shuffled if mode=='Shuffle' else alternating
            w, velocity = np.zeros(10), np.zeros(10)
            errors, resets = [initial_rmse], 0
            for j,b in enumerate(sequence):
                if j and j%4==0 and (mode=='Periodic' or mode=='Product' and trigger):
                    velocity[:] = 0
                    resets += 1
                velocity = (0 if mode=="GD" else .9)*velocity-eta*(h[b]@w-g[b])
                w += velocity
                errors.append(np.sqrt(np.mean((z[test]@w-target[test])**2)))
            hits = np.flatnonzero(np.array(errors)<=.8*initial_rmse)
            rows.append((seed,fraction,mode,max(errors)/initial_rmse,errors[-1],int(hits[0]) if hits.size else 257,resets,np.linalg.norm(product,2)))
out=Path(__file__).with_name('restart_results.csv')
with out.open('w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['seed','fraction','method','peak_ratio','final_rmse','first_hit','resets','product_norm'])
    writer.writerows(rows)
for t in [.30,.50,.70]:
    for mode in ['Fixed','Shuffle','Periodic','Product','GD']:
        a=np.array([r[3:] for r in rows if r[1]==t and r[2]==mode])
        print(t, mode, 'median peak %.3g, >2 %d, median final %.3g, hits %d, hit median %.1f, resets %d' %
          (np.median(a[:,0]),sum(a[:,0]>2),np.median(a[:,1]),sum(a[:,2]<257),np.median(a[:,2]),sum(a[:,3]>0)))

