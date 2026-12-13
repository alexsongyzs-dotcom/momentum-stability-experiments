"""Algorithm 1. Provide Hessians evaluated before each heavy-ball update."""
import numpy as np

def diagnose(hessians, eta, beta, window, stride=1, budget=100.0):
    H = np.asarray(hessians, dtype=float)
    if H.ndim != 3 or H.shape[1] != H.shape[2]:
        raise ValueError("Expected T by d by d Hessian array")
    if not (0 < beta < 1 and eta > 0 and 0 < window <= len(H) and stride > 0 and budget > 1):
        raise ValueError("Invalid heavy-ball or window parameters")
    d = H.shape[1]
    eye = np.eye(d)
    for start in range(0,len(H)-window+1,stride):
        P = np.eye(2*d)
        log_gain = peak = 0.
        peak_length = 0
        for k, h in enumerate(H[start:start+window],1):
            top = ((1+beta)*eye - eta*h) @ P[:d] - beta*P[d:]
            Q = np.vstack((top,P[:d]))
            norm = np.linalg.norm(Q,2)
            P = Q/norm
            log_gain += np.log(norm)
            if log_gain > peak:
                peak,peak_length = log_gain,k
        yield dict(start=start,end_log_gain=log_gain,peak_log_gain=peak,
                   peak_length=peak_length,flag=bool(peak>np.log(budget)))
