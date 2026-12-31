"""Audit patch application, repro.py, adversarial edge cases, and full offline reproducibility of repo/."""
import ast
import json
import logging
import pathlib
import shutil
import subprocess
import sys
import tempfile
import typing

ROOT = pathlib.Path(__file__).resolve().parents[1]
WORK = ROOT / "work"

print("=== 1. Test repro.py on unmodified skydiscover & shinkaevolve ===")
out1 = subprocess.run(
    [sys.executable, str(ROOT / "repo/upstream/repro.py"), str(ROOT / "skydiscover"), str(ROOT / "shinkaevolve")],
    capture_output=True, text=True, check=True
)
print(out1.stdout.strip())

print("\n=== 2. Apply patch cleanly to a copy of skydiscover/ in work/ ===")
sky_copy = WORK / "sky_copy"
if sky_copy.exists():
    shutil.rmtree(sky_copy)
shutil.copytree(ROOT / "skydiscover/skydiscover/optimize/extras/external", sky_copy / "skydiscover/optimize/extras/external")
patch_res = subprocess.run(
    ["patch", "-p1", "-i", str(ROOT / "repo/upstream/skydiscover-shinka-correct-json.patch")],
    cwd=sky_copy, capture_output=True, text=True
)
print(f"patch exit code: {patch_res.returncode}")
print(patch_res.stdout.strip())
if patch_res.stderr.strip():
    print("STDERR:", patch_res.stderr.strip())
assert patch_res.returncode == 0, "Patch did not apply cleanly!"

print("\n=== 3. Test repro.py on patched skydiscover copy ===")
out2 = subprocess.run(
    [sys.executable, str(ROOT / "repo/upstream/repro.py"), str(sky_copy), str(ROOT / "shinkaevolve")],
    capture_output=True, text=True, check=True
)
print(out2.stdout.strip())

print("\n=== 4. Adversarial edge cases on patched bridge wrapper ===")
src = (sky_copy / "skydiscover/optimize/extras/external/shinkaevolve_backend.py").read_text()
bridge = next(
    n.value.value for n in ast.walk(ast.parse(src))
    if isinstance(n, ast.AugAssign) and getattr(n.target, "id", "") == "eval_str"
)

edge_cases = [
    ("valid normal", '{"combined_score": 0.97, "validity": 1.0}'),
    ("valid no validity key", '{"combined_score": 0.97}'),
    ("valid score=0.0", '{"combined_score": 0.0}'),
    ("valid negative score", '{"combined_score": -5.0}'),
    ("score is True (bool!)", '{"combined_score": True}'),
    ("score is False (bool!)", '{"combined_score": False}'),
    ("score is NaN", '{"combined_score": float("nan")}'),
    ("score is +inf", '{"combined_score": float("inf")}'),
    ("score is -inf", '{"combined_score": float("-inf")}'),
    ("score is None", '{"combined_score": None}'),
    ("score is string", '{"combined_score": "0.5"}'),
    ("no combined_score (other metric)", '{"accuracy": 0.95}'),
    ("validity is None", '{"combined_score": 0.5, "validity": None}'),
    ("validity is 0.0", '{"combined_score": 0.5, "validity": 0.0}'),
    ("validity is -1.0", '{"combined_score": 0.5, "validity": -1.0}'),
    ("validity is NaN", '{"combined_score": 0.5, "validity": float("nan")}'),
    ("validity is False (bool)", '{"combined_score": 0.5, "validity": False}'),
    ("validity is True (bool)", '{"combined_score": 0.5, "validity": True}'),
    ("validity is string '1.0'", '{"combined_score": 0.5, "validity": "1.0"}'),
    ("error string", '{"combined_score": 0.5, "error": "boom"}'),
    ("error empty string", '{"combined_score": 0.5, "error": ""}'),
    ("error is 0.0 (SkyDiscover container)", '{"combined_score": 0.5, "error": 0.0}'),
    ("ALE-Bench WA", '{"combined_score": 0.0, "judge_result": "WA"}'),
    ("ALE-Bench TLE minimize", '{"combined_score": -9223372036854775808, "judge_result": "TLE"}'),
    ("ALE-Bench CE", '{"overall_score": 0.0, "error": "compile fail"}'),
]

for name, ret in edge_cases:
    with tempfile.TemporaryDirectory() as d:
        ev = pathlib.Path(d) / "evaluate.py"
        ev.write_text(f"def evaluate(p):\n    return {ret}\n" + bridge)
        r = subprocess.run([sys.executable, str(ev), "--program_path", "x", "--results_dir", d + "/r"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            err_line = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "unknown"
            print(f"  {name:38s} -> CRASH (rc={r.returncode}): {err_line}")
        else:
            cj = json.loads((pathlib.Path(d) / "r/correct.json").read_text())
            print(f"  {name:38s} -> correct={str(cj['correct']):5s}  error={cj['error']!r}")

print("\n=== 5. Check SkyDiscover benchmarks for evaluators without combined_score or with validity/error ===")
import glob
eval_files = sorted(glob.glob(str(ROOT / "skydiscover/benchmarks/**/evaluator*.py"), recursive=True))
no_cs = []
has_val = []
has_eval_res = []
for f in eval_files:
    txt = pathlib.Path(f).read_text(errors="replace")
    if "combined_score" not in txt:
        no_cs.append(f.replace(str(ROOT) + "/", ""))
    if '"validity"' in txt or "'validity'" in txt:
        has_val.append(f.replace(str(ROOT) + "/", ""))
    if "EvaluationResult" in txt:
        has_eval_res.append(f.replace(str(ROOT) + "/", ""))
print(f"Total benchmark evaluator*.py files: {len(eval_files)}")
print(f"  Without 'combined_score': {len(no_cs)} -> {no_cs[:10]}")
print(f"  With 'validity':          {len(has_val)} -> {has_val[:10]}")
print(f"  With 'EvaluationResult':  {len(has_eval_res)} -> {has_eval_res[:10]}")
