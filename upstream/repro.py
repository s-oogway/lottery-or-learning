"""Reproduce: SkyDiscover's ShinkaEvolve bridge -> every valid program is 'incorrect'. No LLM calls.
usage: python repro.py <skydiscover checkout> <ShinkaEvolve checkout>
Uses the bridge text from SkyDiscover and load_results() from ShinkaEvolve, unmodified."""
import ast,sys,json,subprocess,tempfile,pathlib,logging,typing,textwrap
sky,shinka=map(pathlib.Path,sys.argv[1:3])
src=(sky/"skydiscover/optimize/extras/external/shinkaevolve_backend.py").read_text()
bridge=next(n.value.value for n in ast.walk(ast.parse(src)) if isinstance(n,ast.AugAssign) and getattr(n.target,"id","")=="eval_str")
g=(shinka/"shinka/utils/general.py").read_text(); ns={"json":json,"Path":pathlib.Path,"Optional":typing.Optional,"Any":typing.Any,"logger":logging.getLogger("x"),"load_result_logs":lambda d:{}}
for n in ast.parse(g).body:
    if isinstance(n,ast.FunctionDef) and n.name in("load_results","_load_json","_unreadable_json"): exec(ast.get_source_segment(g,n),ns)
for name,ret in {"valid program":'{"combined_score": 0.97, "validity": 1.0}',"evaluator reports error":'{"combined_score": 0.0, "error": "boom"}',"score is NaN":'{"combined_score": float("nan")}',"validity is None":'{"combined_score": 0.5, "validity": None}',"no score":'{"overall_score": 0.0}',"validity 0":'{"combined_score": 0.0, "validity": 0.0}'}.items():
    with tempfile.TemporaryDirectory() as d:
        ev=pathlib.Path(d)/"evaluate.py"; ev.write_text(f"def evaluate(p):\n    return {ret}\n"+bridge)
        subprocess.run([sys.executable,str(ev),"--program_path","x","--results_dir",d+"/r"],check=True)
        r=ns["load_results"](d+"/r"); print(f"{name:26s} score={r['metrics'].get('combined_score')}  correct={r['correct']['correct']}")
