from pathlib import Path
import subprocess, sys, platform, hashlib
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parent
logs = root / "logs"
logs.mkdir(exist_ok=True)
jobs = ["experiments.py", "real_experiment.py", "restart_experiment.py",
        "network.py", "network.py --ridge .03"]

def run(command):
    name = Path(command.split()[0]).stem + ("_ridge" if "--ridge" in command else "")
    with (logs / (name + ".log")).open("w", encoding="utf8") as f:
        print("python", command, file=f, flush=True)
        result = subprocess.run([sys.executable, "-u", *command.split()], cwd=root,
                                stdout=f, stderr=subprocess.STDOUT)
        print("exit", result.returncode, file=f)
    result.check_returncode()

if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(run, jobs[:-1]))
    run(jobs[-1])  # Reuse the archive downloaded by the primary run.
    run("checkpoint.py")
    run("checkpoint.py --ridge .03")
    run("checkpoint_summary.py")
    run("empirical_figures.py")  # Wait for both pairs of real-data CSVs.
    with (logs / "manifest.txt").open("w", encoding="utf8") as f:
        print(platform.system(), platform.machine(), platform.python_version(), file=f)
        for line in (root / "requirements.txt").read_text().splitlines():
            pkg = line.split("==")[0]
            print(pkg, version(pkg), file=f)
        for pattern in ["*.py", "*.csv", "data/*.npz", "figures/*.png"]:
            for path in sorted(root.glob(pattern)):
                print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(root).as_posix(), file=f)
