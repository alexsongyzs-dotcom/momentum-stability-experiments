"""MNIST trajectory and tangent tests. Run from any directory."""
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
import csv, urllib.request
root=Path(__file__).resolve().parent
path=root/'data'/'mnist.npz'
path.parent.mkdir(exist_ok=True)
if not path.exists():
    urllib.request.urlretrieve('https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz',path)
data=np.load(path)
def digits(split):
    y=data['y_'+split]
    sel=y<2
    x=data['x_'+split][sel].reshape(-1,4,7,4,7).mean((2,4))/255
    return np.column_stack([x.reshape(-1,16),np.ones(len(x))]),y[sel].astype(float)*2-1
train,labels=digits('train')
test,truth=digits('test')
import argparse
parser=argparse.ArgumentParser()
parser.add_argument("--ridge",type=float,default=.01)
ridge=parser.parse_args().ridge
beta=.9
def derivatives(w,x,y,weights):
    Z=np.tanh(x@w[:34].reshape(2,17).T)
    v=w[34:]
    error=Z@v-y
    D=1-Z**2
    jac=np.column_stack([x*(D[:,k]*v[k])[:,None] for k in range(2)]+[Z])
    H=jac.T@(weights[:,None]*jac)+ridge*np.eye(36)
    for k in range(2):
        sl=slice(k*17,k*17+17)
        z=D[:,k]*weights*error
        H[sl,sl]+=x.T@((-2*v[k]*Z[:,k]*z)[:,None]*x)
        H[sl,34+k]+=x.T@z
        H[34+k,sl]=H[sl,34+k]
    return jac.T@(weights*error)+ridge*w,H,jac

def setup(seed):
    rng=np.random.default_rng(seed)
    ix=rng.choice(len(labels),256,replace=False)
    x,y=train[ix],labels[ix]*.25
    w=rng.normal(0,.15,36)
    for _ in range(500):
        g,H,_=derivatives(w,x,y,np.ones(256)/256)
        w-=.3*g
    g,H,_=derivatives(w,x,y,np.ones(256)/256)
    direction=g/np.linalg.norm(g)
    curv=np.array([direction@derivatives(w,X[None],np.array([Y]),np.ones(1))[1]@direction for X,Y in zip(x,y)])
    sign=np.ones(256)
    sign[np.argsort(curv)[:128]]=-1
    eta=1.9/np.linalg.eigvalsh(H)[-1]
    v=np.linalg.eigh(H)[1][:,-1]
    delta=eta*v@(derivatives(w,x,y,(1+sign)/256)[1]-H)@v
    return w,x,y,sign,eta,delta

def run(init,mode,steps,scale=1,h=None,beta=beta):
    w,x,y,sign,eta,delta=init
    w=w.copy()
    eta*=scale
    velocity=np.zeros_like(w)
    P=np.eye(72)
    cov=np.zeros_like(P)
    logscale=0.
    trace=[]
    for i in range(steps):
        mix=(-1)**(i//mode+1) if h is None else (-1)**i*np.cos(2*np.pi*h*i)*np.clip(.15/delta,-1,1)
        weights=(1+sign*mix)/256
        g,H,jac=derivatives(w,x,y,weights)
        M=np.block([[(1+beta)*np.eye(36)-eta*H,-beta*np.eye(36)],[np.eye(36),np.zeros((36,36))]])
        velocity=beta*velocity-eta*g
        w+=velocity
        if h is None:
            P=M@P
            size=np.linalg.norm(P,2)
            trace.append(np.log(size))
        else:
            cov=M@cov@M.T
            U=eta*jac*weights[:,None]
            cov[:36,:36]+=np.exp(-logscale)*(U.T@U)
            if cov.trace()>1e30:
                logscale+=np.log(cov.trace())
                cov/=cov.trace()
            trace.append(logscale+np.log(cov.trace()))
    accuracy=np.mean(np.sign(np.tanh(test@w[:34].reshape(2,17).T)@w[34:])==truth)
    return trace[-1],max(trace),accuracy
if __name__=='__main__':
    with threadpool_limits(limits=1), (root/('network.csv' if ridge==.01 else 'network_ridge.csv')).open('w',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(['seed','mode','scale','h','eta','delta','end','peak','accuracy'])
        for seed in range(10):
            init=setup(seed)
            for scale in [.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1]:
                for mode in [1,2]:
                    writer.writerow([seed,mode,scale,0,init[-2]*scale,init[-1],*run(init,mode,128,scale)])
            for n in ([32,64,128,256,512] if ridge==.01 else []):
                writer.writerow([seed,0,1,1/n,*init[-2:],*run(init,0,n,h=1/n)])

