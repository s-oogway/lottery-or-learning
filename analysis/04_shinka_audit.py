"""Independent check on the raw ShinkaEvolve logs in EvoTrace (streams ~25 MB, stores counts only)."""
import json,re,sys,urllib.request,urllib.parse,csv,pathlib
ROOT=pathlib.Path(__file__).parents[1]; B="https://huggingface.co/datasets/ZIB-IOL/EvoTrace/"
t=json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/ZIB-IOL/EvoTrace/tree/main/shinkaevolve?recursive=false"))
runs=[x["path"] for x in t if x["type"]=="directory"]
for w in [r for r in runs if r.endswith("_seed")]:
    runs.remove(w); runs+=[x["path"] for x in json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/ZIB-IOL/EvoTrace/tree/main/"+w)) if x["type"]=="directory"]
pat={"random_incorrect_parent":r"No correct programs\. Randomly sampled incorrect program","fix_mode":r"FIX MODE: Attempting","evaluated_correct_true":r"correct[=:] ?True","evaluated_correct_false":r"has valid results - correct=False","embedding_auth_error":r"Error getting embedding: Error code: 401"}
w=csv.writer(open(ROOT/"results/shinka_log_audit.csv","w",newline="")); w.writerow(["run",*pat])
for r in sorted(runs):
    s=urllib.request.urlopen(B+"resolve/main/"+urllib.parse.quote(r+"/evolution_run.log")).read().decode(errors="replace")
    row=[len(re.findall(p,s)) for p in pat.values()]; w.writerow([r.split("/",1)[1],*row]); print(r.split("/",1)[1][:46].ljust(47),dict(zip(pat,row)))
