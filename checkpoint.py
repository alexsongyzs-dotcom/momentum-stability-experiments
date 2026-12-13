"""Compare checkpoint-only predictions with realized MNIST amplification."""
import csv
import numpy as np
from threadpoolctl import threadpool_limits
from network import root, ridge, setup, derivatives, run


def predict(init, mode, step, beta, horizon=128):
    w, x, y, sign, eta, _ = init
    eye = np.eye(w.size)
    matrices = []
    for polarity in (-1, 1):
        _, hessian, _ = derivatives(w, x, y, (1 + polarity * sign) / len(x))
        matrices.append(np.block([[(1 + beta) * eye - eta * step * hessian, -beta * eye],
                                  [eye, np.zeros_like(eye)]]))
    product = np.eye(2 * w.size)
    terminal = peak = 0.
    for i in range(horizon):
        product = matrices[(i // mode) % 2] @ product
        size = np.linalg.norm(product, 2)
        terminal += np.log(size)
        product /= size
        peak = max(peak, terminal)
    return terminal, peak


if __name__ == '__main__':
    with threadpool_limits(limits=1), (root / f'checkpoint_{ridge:.2f}.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['seed','mode','step','beta','pred_end','pred_peak','actual_end','actual_peak','accuracy'])
        for seed in range(10):
            init = setup(seed)
            for step in [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]:
                for beta in [0., .9]:
                    for mode in [1, 2]:
                        prediction = predict(init, mode, step, beta)
                        measured = run(init, mode, 128, step, beta=beta)
                        writer.writerow([seed,mode,step,beta,*prediction,*measured])
