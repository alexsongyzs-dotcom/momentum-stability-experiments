# Heavy-ball stability experiments

Use Python 3.12 in a fresh virtual environment. Run these commands from this directory.

```sh
python -m pip install -r requirements.txt
python run_all.py
```

The runner replaces the reference CSVs, plots and logs. Use a separate checkout to preserve a baseline. The first network run fetches MNIST from the Keras dataset mirror. For offline use, cache it as data/mnist.npz first. Diabetes is bundled with scikit-learn. The paper is independent of this directory. Its appendices give the protocols and detailed tables.

Each log in logs/ captures the command, output and exit status. The network scripts write per-run summaries to CSV and are silent on success. The manifest records software versions and SHA-256 checksums of inputs, scripts and results. Binary hashes may differ across platforms.

## Reproducing the main figures

All five figures are supplied as 600 dpi PNGs in `figures/`. Regenerating them requires pdflatex, PGF, geometry, underscore, amsmath, Times fonts and pdftocairo (Poppler) or Ghostscript. Compiling the paper with the supplied PNGs requires no image conversion.

| Paper | PNG | Command |
| --- | --- | --- |
| Figures 1–3 | ordering, peaks, rates | `python experiments.py` |
| Figure 4 | diabetes | `python empirical_figures.py` |
| Figure 5 | mnist | `python empirical_figures.py` |

The last command draws both real-data figures from the four released CSVs without training or downloading data. To recreate the Diabetes records, run `python real_experiment.py` and `python restart_experiment.py`. For MNIST run both network commands below. The full runner performs these steps in dependency order.

Figure 4 compares exponents on all rows and, separately, paired test errors on held-out splits. Figure 5 uses the same ten seeds at every step size. Its accuracy bands span the 25th to 75th percentiles. Each calibrated noise path is centered by the common median at period 32, so the dark curve is the difference of medians.

## Data files and individual runs

- periodic.csv records the initial-state log base 10 gain for two permutations.
- frequency.csv contains natural log operator norms, not rates. Divide by n for n > 0. The near_float column is a numerical sensitivity diagnostic. Use near_mp for the reference.
- peaks.csv gives natural log gains for the initial quarter and the window from phase -tau.
- noise.csv reports log covariance trace and the scaled variance at the time used in the lower bound.
- real_results.csv contains every step-size comparison. The metric measures stability of trajectory differences, not accuracy.

Floating-point diagnostics may vary across environments. High-precision calculations use mpmath. All random partitions use a fixed seed.

Run the following from this folder after installing requirements.txt.

- python restart_experiment.py reproduces restart_results.csv for held-out Diabetes regression.
- python network.py reproduces network.csv for ridge 0.01, including the detuning study.
- python network.py --ridge .03 reproduces network_ridge.csv for the additional ordering study.
- diagnostic.py implements the sliding-window diagnostic. Pass a sequence of batch Hessians to diagnose.
- In the network CSVs, modes 1 and 2 indicate alternating and grouped orders. Mode 0 records log covariance traces. For that mode restrict to abs(delta) >= 0.15 for the calibrated comparison.
- data/mnist.npz is the cached Keras MNIST archive. The script downloads it if missing.

Run python checkpoint.py and python checkpoint.py --ridge .03 to reproduce the checkpoint-only forecasts and matched zero-momentum runs. Run python checkpoint_summary.py after both runs for the comparison against realized gains.
