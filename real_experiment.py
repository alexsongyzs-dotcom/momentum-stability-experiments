"""Reproduce the batch reordering experiment and tab:real without network access.

The data bundled with scikit-learn are from Efron et al. (2004),
"Least Angle Regression", doi:10.1214/009053604000000067.
Run python real_experiment.py with Python >=3.10, NumPy and scikit-learn >=1.1.
"""

from pathlib import Path
import csv

import numpy as np
from sklearn.datasets import load_diabetes
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
BETAS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99)
GRID = np.arange(1, 100, dtype=float) / 100
CONTROL_SPLITS = 100
RIDGE = 0.1


def partitions(x):
    """Use all rows, in two equal batches, for each repeat."""
    pc = np.linalg.eigh(x.T @ x)[1][:, -1]
    yield np.argsort((x @ pc) ** 2, kind="stable").reshape(2, -1)
    rng = np.random.Generator(np.random.PCG64(0))
    for _ in range(CONTROL_SPLITS):
        yield rng.permutation(len(x)).reshape(2, -1)


def transfer(h, beta, eta):
    """One heavy-ball step in the current/previous position coordinates."""
    d = len(h)
    eye = np.eye(d)
    m = np.zeros((len(eta), 2 * d, 2 * d))
    m[:, :d, :d] = (1 + beta) * eye - eta[:, None, None] * h
    m[:, :d, d:] = -beta * eye
    m[:, d:, :d] = eye
    return m


def lyapunov(product):
    """Per-update asymptotic log growth for a repeated length-four word."""
    return np.log(np.max(np.abs(np.linalg.eigvals(product)), axis=-1)) / 4


def verify_pair(x, y, idx, h, beta, eta):
    # Direct difference of two affine heavy-ball steps must recover the
    # homogeneous map. This removes the target without assuming interpolation.
    d = x.shape[1]
    u, v = np.arange(2 * d, dtype=float), np.arange(2 * d, dtype=float)[::-1]
    for batch, hj in zip(idx, h):
        def advance(z):
            w = z[:d]
            g = x[batch].T @ (x[batch] @ w - y[batch]) / len(batch) + RIDGE * w
            return np.concatenate([w + beta * (w - z[d:]) - eta * g, w])

        check = transfer(hj, beta, np.array([eta]))[0] @ (u - v)
        np.testing.assert_allclose(advance(u) - advance(v), check, atol=1e-12)


def table_text(counts):
    rows = []
    for beta, freq in zip(BETAS, counts):
        # Codes 0,1,2,3 denote stable/stable, unstable/stable,
        # stable/unstable, unstable/unstable, respectively.
        control = freq[1:, 1] + freq[1:, 2]
        vals = " & ".join(map(str, freq[0]))
        stat = f"{control.mean():.1f}" + r"\pm" + f"{control.std(ddof=1):.1f}"
        rows.append(f"{beta:g} & {vals} & $ {stat} $" + r" \\")
    return r"""\begin{table}[t]
\centering
\caption{Diabetes regression. Counts over 99 step sizes for the principal-component split. S and U denote stable and unstable, respectively, in the order ABAB, AABB. The last column gives the number of disagreements (US + SU) for random balanced splits (mean $\pm$ sample s.d., 100 splits).}
\label{tab:real}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{@{}rrrrrr@{}}
\toprule
$\beta$ & SS & US & SU & UU & Random \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""


def main():
    x, y = load_diabetes(return_X_y=True, scaled=True)
    x *= np.sqrt(len(x))
    counts = np.zeros((len(BETAS), CONTROL_SPLITS + 1, 4), dtype=int)
    with (ROOT / "real_results.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "beta", "t", "eta", "max_curvature",
                         "exponent_ABAB", "exponent_AABB"])
        for split, idx in enumerate(partitions(x)):
            h = np.array([x[b].T @ x[b] / len(b) + RIDGE * np.eye(x.shape[1])
                          for b in idx])
            spectrum = np.linalg.eigvalsh(h)
            upper = spectrum.max()
            if split == 0:
                print("min/max batch eigenvalues", spectrum[:, [0, -1]])
                print("commutator Frobenius norm", np.linalg.norm(h[0] @ h[1] - h[1] @ h[0]))
            for j, beta in enumerate(BETAS):
                eta = GRID * (2 * (1 + beta) / upper)
                assert spectrum.min() > 0 and eta.max() * upper < 2 * (1 + beta)
                if split == 0:
                    verify_pair(x, y, idx, h, beta, eta[49])
                a, b = (transfer(hj, beta, eta) for hj in h)
                alt = lyapunov(b @ a @ b @ a)
                block = lyapunov(b @ b @ a @ a)
                assert np.isfinite([alt, block]).all()
                assert np.abs([alt, block]).min() > 1e-10
                codes = (alt > 0).astype(int) + 2 * (block > 0)
                counts[j, split] = np.bincount(codes, minlength=4)
                if beta == 0:
                    assert not np.any(codes)
                for t, step, la, lb in zip(GRID, eta, alt, block):
                    writer.writerow(["PC1" if split == 0 else split, beta, t, step, upper, la, lb])
    output = table_text(counts)
    (ROOT / "real_results.tex").write_text(output, encoding="ascii")
    print(output)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
