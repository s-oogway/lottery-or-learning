"""Copy repo/ to work/repo_copy/, run unit tests and all offline analysis scripts, diff against repo/results/."""
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
COPY = ROOT / "work/repo_copy"

if COPY.exists():
    shutil.rmtree(COPY)
shutil.copytree(REPO, COPY, ignore=shutil.ignore_patterns(".git"))

print("=== 1. Unit tests ===")
r = subprocess.run([sys.executable, "tests/test_core.py", "-v"], cwd=COPY, capture_output=True, text=True)
print(r.stdout)
print(r.stderr)
assert r.returncode == 0, "Unit tests failed!"

print("=== 2. Offline scripts (01, 03, 06, 08, 09, 11, 12, 10) ===")
for sc in [
    "analysis/01_power.py",
    "analysis/03_evotrace.py",
    "analysis/06_robustness.py",
    "analysis/08_causal.py",
    "analysis/09_calibration.py",
    "analysis/11_drift_null.py",
    "analysis/12_stress.py",
    "analysis/10_figure.py",
]:
    print(f"--- Running {sc} ---")
    r = subprocess.run([sys.executable, sc], cwd=COPY, capture_output=True, text=True)
    if r.returncode != 0:
        print("STDOUT:", r.stdout)
        print("STDERR:", r.stderr)
        raise SystemExit(f"Script {sc} failed!")
    print(r.stdout.strip()[:400])

print("\n=== 3. Diff results/ against repo/results/ ===")
d = subprocess.run(["diff", "-rq", str(REPO / "results"), str(COPY / "results")], capture_output=True, text=True)
print(f"diff exit code: {d.returncode}")
print(d.stdout.strip() or "(no differences)")
if d.returncode != 0:
    # Show text diffs for any non-binary files
    for line in d.stdout.strip().splitlines():
        if not line.endswith("figure.png differ"):
            parts = line.split()
            if len(parts) >= 4:
                f1, f2 = parts[1], parts[3]
                dd = subprocess.run(["diff", "-u", f1, f2], capture_output=True, text=True)
                print(dd.stdout[:2000])
