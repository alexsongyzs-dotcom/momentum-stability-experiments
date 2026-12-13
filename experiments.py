"""Recompute the scalar experiments and figures for the manuscript."""
import csv
from pathlib import Path
from math import acos, cos, floor, log, pi, sqrt
import numpy as np
import mpmath as mp
from scipy.integrate import quad
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
mpl.rcParams.update({"font.family":"serif","font.size":8,
    "pgf.texsystem":"pdflatex","pgf.rcfonts":False,"pgf.preamble":r"\usepackage{times,amsmath}",
    "axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,
    "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
    "axes.edgecolor":"#606b78","axes.labelcolor":"#212833",
    "axes.linewidth":0.65,"axes.grid":True,"grid.alpha":0.23,
    "lines.linewidth":1.45,"legend.fontsize":7,"legend.frameon":False,
    "savefig.pad_inches":0.035})
INK, BLUE, RED, GOLD = "#172638", "#007789", "#b53826", "#ad7216"
b = 0.9
def save(fig,name):
    fig.savefig(FIG / (name+".png"),backend="pgf",bbox_inches="tight",dpi=600,facecolor="white")
    plt.close(fig)
def r(d):
    return .5*(d+np.sqrt(d*d+4*b))
def mat(t):
    return np.array([[t,-b],[1.,0.]])
def trajectory(t):
    """Return log spectral norms of the prefix products including the identity."""
    p = np.eye(2)
    out = np.zeros(len(t)+1)
    scale = 0.
    for i,v in enumerate(t,1):
        a,c,e,f = p.ravel()
        p = np.array([[v*a-b*e,v*c-b*f],[a,c]])
        # Exact operator norm of a real 2 x 2 matrix, two hypotenuses.
        a,c,e,f = p.ravel()
        size = .5*(np.hypot(a+f,c-e)+np.hypot(a-f,c+e))
        scale += log(size)
        p /= size
        out[i] = scale
    return out

def write_rows(name,header,rows):
    with (ROOT/(name+".csv")).open("w", newline="",encoding="utf8") as file:
        w=csv.writer(file)
        w.writerow(header)
        w.writerows(rows)

def periodic():
    d=.3
    per=[]
    fig,ax=plt.subplots(figsize=(3.18,1.82))
    for name,c in zip(("AB","AABB"),(RED,BLUE)):
        v = np.array([d if x=="A" else -d for x in name])
        p=np.eye(2)
        for a in v:
            p=mat(a)@p
        exponent = log(max(abs(np.linalg.eigvals(p))))/len(v)
        assert abs(p.trace()-([0,-d*d-2*b,0,d**4+2*b*b][len(v)-1]))<1e-10
        xx=[1.,1.]
        for value in np.tile(v,160//len(v)):
            xx.append(value*xx[-1]-b*xx[-2])
        y = np.log10(np.hypot(xx[1:],xx[:-1])/sqrt(2))
        print(name,exponent,y[-1])
        per.append(y)
        ax.plot(y,c=c,label=name+" repeated")
    ax.axhline(0,lw=.65,color=INK,ls=":")
    ax.set(xlabel="Updates",ylabel=r"$\log_{10}(\|X_n\|_2/\|X_0\|_2)$",xlim=(0,160))
    ax.legend(loc="upper left")
    write_rows("periodic",["n","log10_AB","log10_AABB"],zip(range(161),*per))
    save(fig,"ordering")

def near(n,prec):
    # The sign-gauged product has exactly the same singular values.
    with mp.workdps(prec):
        h=mp.sqrt(2)/1000
        a,c,e,f=mp.mpf(1),mp.mpf(0),mp.mpf(0),mp.mpf(1)
        beta=mp.mpf('0.9')
        yy=[0.]
        for j in range(n):
            t=mp.cos(2*mp.pi*h*j)/2
            a,c,e,f=t*a+beta*e,t*c+beta*f,a,c
            size=(mp.sqrt((a+f)**2+(c-e)**2)+mp.sqrt((a-f)**2+(c+e)**2))/2
            yy.append(float(mp.log(size)))
    return np.array(yy)

def quasi():
    d=.5
    n=1200
    j=np.arange(n)
    vals=[]
    for alpha in [.5,(sqrt(5)-1)/2,sqrt(2)-1,sqrt(3)/3,.5+sqrt(2)/1000]:
        v=-d*np.cos(2*pi*alpha*j)
        y=trajectory(v)
        if alpha==.5+sqrt(2)/1000:
            safe=near(n,120)
            assert np.max(np.abs(near(n,80)-safe)) < 1e-10
            print("near, binary64",y[-1]/n,"max gap",max(abs(y-safe)))
            vals.append(y)
            y=safe
        vals.append(y)
        print("alpha",alpha,"rate",y[-1]/n,"peak",max(y),"step",np.argmax(y))
    write_rows("frequency",["n","half","golden","sqrt2_minus1","sqrt3_div3","near_float","near_mp"],zip(range(n+1),*vals))
    fig,ax=plt.subplots(figsize=(3.2,1.9))
    for k,c,lab in [(0,RED,"Period two"),(1,BLUE,"Golden ratio mod 1"),(5,GOLD,"Near period two")]:
        ax.plot(np.arange(1,n+1),vals[k][1:]/np.arange(1,n+1),color=c,label=lab)
    ax.axhline(log(b)/2,color=INK,ls="--",lw=.85)
    ax.set(xlim=(0,n),ylim=(-.095,.265),xlabel="Updates",ylabel=r"$n^{-1}\log\|\Phi_n\|_2$")
    ax.legend(loc="center right",handlelength=1.6)
    save(fig,"rates")

def peaks():
    rows=[]
    fig,axs=plt.subplots(1,3,figsize=(6.70,2.12),layout="constrained")
    for d,c in [(0.15,BLUE),(0.5,RED)]:
        tau=acos((1-b)/d)/(2*pi)
        g=lambda t: log(r(abs(d*cos(2*pi*t))))
        area=quad(g,0,tau,epsabs=1e-14)[0]
        mean=4*quad(g,0,.25)[0]
        print("delta",d,"tau",tau,"J",area,"mean",mean)
        for k in range(6,16):
            h=sqrt(2)*2**(-k)
            n=floor(.25/h)
            w=floor(2*tau/h)
            def phase(z,m):
                j=np.arange(m)
                return -d*(-1.)**j*np.cos(2*pi*(z+h*j))
            y=trajectory(phase(0.,n))
            # A window starting at phase -tau is independent of the phase-zero run.
            yz=trajectory(phase(-tau,w))[-1]
            j=np.arange(n)
            sums=np.cumsum(np.log(r(d*np.cos(2*pi*h*j))))
            assert np.max(y[1:]-sums) <= -.5*log(b)+1.e-8
            assert np.min(y[1:]-sums) >= .5*log((1+b)/(1+r(d)**2))-1.e-8
            if k==6:
                p=np.eye(2)
                for i,x in enumerate(phase(0.,n),1):
                    p=mat(x)@p
                    assert abs(y[i]-log(np.linalg.norm(p,2))) < 1e-12
            rows.append((d,k,h,area,mean,tau,n,np.argmax(y),max(y),h*max(y)/area,
                         w,yz,h*yz/(2*area)))
            if d==.5 and k in [6,8,12]:
                axs[0].plot(h*np.arange(n+1),h*y,label=rf"$k={k}$",
                            color={6:GOLD,8:BLUE,12:RED}[k])
        print("last",rows[-1])
        group=[row for row in rows if row[0]==d]
        for ax,col in zip(axs[1:],(9,12)):
            ax.plot([z[1] for z in group],[z[col] for z in group],marker="o",
                    markersize=3, label=rf"$\delta={d:g}$",color=c)
            ax.axhline(1.,color=INK,ls=":",lw=1.)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.set_xlabel(r"$k$ in $h=\sqrt{2}\,2^{-k}$")
    ax=axs[0]
    from scipy.integrate import cumulative_trapezoid
    t=np.linspace(0,.25,1001)
    ax.plot(t,cumulative_trapezoid(np.log(r(.5*np.cos(2*pi*t))),t,initial=0),
            ls="--",lw=1,color=INK,label="Integral")
    ax.set(xlabel=r"Slow time $nh$",ylabel=r"$h\log\|\Phi_n\|_2$",xlim=(0,.25))
    ax.set_xticks([0,.1,.2,.25])
    ax.legend(loc="upper left",handlelength=1.2,labelspacing=.3)
    axs[1].set_ylabel(r"$h\log G_{1/4}\,/\,J$")
    axs[2].set_ylabel(r"$h\log\|\Phi_m(-\tau)\|_2\,/\,(2J)$")
    axs[1].legend(loc="upper right",handlelength=1.1)
    save(fig,"peaks")
    write_rows("peaks",["delta","k","h","J","mean","tau","quarter_steps","peak_step",
        "log_quarter_peak","scaled_peak","window_steps","log_window","scaled_window"],rows)

def noise():
    """Trace covariance at the end of the second growth interval, eta=sigma=1."""
    d=.15
    tau=acos((1-b)/d)/(2*pi)
    J=quad(lambda t: log(r(d*cos(2*pi*t))),0,tau)[0]
    rows=[]
    for k in range(6,16):
        h=sqrt(2)*2**(-k)
        n=round((.5+tau)/h)
        j=np.arange(n)
        t=-d*(-1.)**j*np.cos(2*pi*h*j)
        cov=np.zeros((2,2))
        for u in t:
            p=mat(u)
            cov=p@cov@p.T
            cov[0,0]+=1+b-u
        z=cov.trace()
        p=np.eye(2)
        ref=0.
        for u in t[::-1]:
            ref+=(1+b-u)*np.dot(p[:,0],p[:,0])
            p=p@mat(u)
        assert abs(z/ref-1)<1e-10
        rows.append([k,h,n,log(z),z*sqrt(h)*np.exp(-4*J/h)])
    print("noise",rows[-1])
    write_rows("noise",["k","h","n","log_trace","normalized"],rows)

if __name__=="__main__":
    periodic()
    quasi()
    peaks()
    noise()
