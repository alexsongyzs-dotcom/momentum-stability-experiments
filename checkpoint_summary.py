"""Summarize pre-run forecasts against realized peak gain and test accuracy."""
import numpy as np
from scipy.stats import spearmanr
from pathlib import Path
root=Path(__file__).resolve().parent
for ridge in ['0.01','0.03']:
 x=np.loadtxt(root/f'checkpoint_{ridge}.csv',delimiter=',',skiprows=1)
 assert len(x)==440
 old=np.loadtxt(root/('network.csv' if ridge=='0.01' else 'network_ridge.csv'),delimiter=',',skiprows=1)
 old=old[old[:,1]>0]
 np.testing.assert_allclose(x[x[:,3]==.9][:,[0,1,2,6,7,8]],old[:,[0,1,2,6,7,8]],rtol=1e-11,atol=1e-11)
 for beta in [0.,.9]:
  for mode in [1,2]:
   u=x[(x[:,3]==beta)&(x[:,1]==mode)]
   p,a,y=u[:,5],u[:,7],u[:,8]
   v=u[u[:,2]==1]
   print(ridge,beta,mode,'MAE',np.mean(abs(p-a)),'rank gain',spearmanr(p,a).statistic,'rank accuracy',spearmanr(p,y).statistic,'max step medians',np.median(v[:,[5,7,8]],axis=0))
