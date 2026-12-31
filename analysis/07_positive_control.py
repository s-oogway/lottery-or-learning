"""EXPLORATORY positive control: ShinkaEvolve with working selection, real LLMs (chchenhui/frugalevo, public logs)."""
import subprocess,json,re,base64,csv; from common import *
def gh(p): return json.loads(subprocess.run(["gh","api",p],capture_output=True,text=True).stdout)
r="chchenhui/frugalevo"; sha="HEAD"; T=[]
top=[x for x in gh(f"repos/{r}/git/trees/{sha}")["tree"] if x["path"]=="runs"][0]["sha"]   # walk per run folder: the full tree is truncated
for f in gh(f"repos/{r}/git/trees/{top}")["tree"]:
    if f["type"]=="tree": T+=[(f["path"]+"/"+x["path"],x["sha"]) for x in gh(f"repos/{r}/git/trees/{f['sha']}?recursive=1")["tree"] if x["path"].endswith("evolution_run.log") and "shinkaevolve/" in x["path"]]
print(len(T),"logs"); runs={}; rows=[]
for p,h in sorted(T):
    s=re.sub(r"\s+"," ",base64.b64decode(gh(f"repos/{r}/git/blobs/{h}")["content"]).decode(errors="replace"))
    ev=re.findall(r"valid results - correct=(True|False), score=(-?[\d.eE+-]+|None|-?inf)",s); rnd=len(re.findall("Randomly sampled incorrect",s))
    x=np.array([float(b) if a=="True" and b!="None" and np.isfinite(float(b)) else -1e18 for a,b in ev]); ok=usable(x) if len(x) else False
    if ok: runs[p]=x; [rows.append([p,i+1,a,b]) for i,(a,b) in enumerate(ev)]
    t=lottery_test(x) if len(x) else None; print(p.replace("/evolution_run.log","")[-62:].ljust(63),"N",len(x),"used" if ok else "skip","random parents",rnd,"" if t is None else f"records {t.records} exp {t.expected:.1f} p {t.p_more:.3f}")
t,s=analyse(runs); show(s); t.to_csv(ROOT/"results/frugalevo_shinka_runs.csv",index=False); json.dump(s,open(ROOT/"results/frugalevo_shinka_summary.json","w"),indent=1)
w=csv.writer(open(ROOT/"data/frugalevo_shinka_scores.csv","w",newline="\n"),lineterminator="\n"); w.writerow(["log","draw","correct","score"]); w.writerows(rows)
