"""D2: autoresearch logs from public GitHub repos. Parsing only is new; tests come unchanged from common.py."""
import glob,os,sys,json,csv; from common import *
src=sys.argv[1]; seen=set(); runs={}; kept=[]; why={}
for f in sorted(glob.glob(src+"/*")):
    k=os.path.basename(f).replace("__","/")
    try: R=list(csv.reader(open(f,errors="replace"),delimiter="\t",quoting=csv.QUOTE_NONE)); c=[h.strip() for h in R[0]].index("val_bpb")
    except (ValueError,IndexError): why[k]="no val_bpb column"; continue
    v=[]
    for r in R[1:]:
        if not any(z.strip() for z in r): continue
        try: x=float(r[c])
        except (ValueError,IndexError): x=float("nan")
        v.append(-x if x>0 and np.isfinite(x) else -1e9)   # crash = worst score
    if len(v)<2: why[k]="empty"; continue
    if tuple(v[:5]) in seen: why[k]="copy"; continue
    seen.add(tuple(v[:5])); x=np.array(v[1:])
    if not usable(x): why[k]="<20 draws or <5 distinct"; continue
    runs[k]=x
print("files",len(glob.glob(src+"/*")),"used",len(runs),pd.Series(why).value_counts().to_dict())
t,s=analyse(runs); show(s); t.to_csv(ROOT/"results/autoresearch_runs.csv",index=False); json.dump(s,open(ROOT/"results/autoresearch_summary.json","w"),indent=1)
w=csv.writer(open(ROOT/"data/autoresearch_scores.csv","w",newline="\n")); w.writerow(["log","draw","neg_val_bpb"]); [w.writerow([k,i+1,y]) for k,x in runs.items() for i,y in enumerate(x)]
json.dump(why,open(ROOT/"results/autoresearch_excluded.json","w"),indent=1)
print(t[["run","N","records","expected","p_more","win2","rec2","exp2","p2_more"]].round(3).to_string())
