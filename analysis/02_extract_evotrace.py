"""EvoTrace programs.jsonl -> data/evotrace_scores.csv (scores and structure only, no code)."""
import json,glob,sys,csv,re,pathlib
src=sys.argv[1]; out=pathlib.Path(__file__).parents[1]/"data/evotrace_scores.csv"
w=csv.writer(open(out,"w")); w.writerow("backend run problem model iteration score seed migrant status parent_score".split())
for p in sorted(glob.glob(src+"/**/programs.jsonl",recursive=True)):
    rel=p[len(src):].strip("/").split("/"); b=rel[0]; run="/".join(rel[1:-1])
    rows=[json.loads(l) for l in open(p)]
    sc=lambda r:(r.get("metrics") or {}).get("combined_score")
    ps={r["id"]:sc(r) for r in rows}
    name=rel[-2]; prob=re.match(r"(?:ale_bench_)?(ahc\d+|circle_packing|heilbronn_convex|heilbronn_triangle|\w+?_autocorr_ineq|signal_processing|uncertainty_ineq)",name).group(1)
    model=next((m for k,m in [("haiku","claude-haiku"),("sonnet","claude-sonnet"),("gflash","gemini-flash"),("gemini-3-flash","gemini-flash"),("dpsk-chat","deepseek-chat"),("reasoner","deepseek-reasoner")] if k in name),"?")
    for i,r in sorted(enumerate(rows),key=lambda t:(t[1]["iteration_found"],t[0])):
        s=sc(r); w.writerow([b,run,prob,model,r["iteration_found"],s if isinstance(s,(int,float)) else "",int(r["iteration_found"]==0),int(bool((r.get("metadata") or {}).get("migrant"))),r["status"],ps.get(r["parent_id"],"")])
