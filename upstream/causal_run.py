"""One evolution run of the real ShinkaEvolve (commit 642664d) through SkyDiscover's evaluator bridge.
A local stub replaces the LLM: it perturbs every number in PARAMS by N(0,.15), identically in both arms.
usage: causal_run.py <bridge .py file> <arm> <seed> <generations> <outdir>"""
import ast,sys,json,re,random,threading,asyncio,sqlite3,http.server,time,os,pathlib,logging
bridge_file,arm,seed,gens,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
rnd=random.Random(1000+seed); lock=threading.Lock(); D=10
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_POST(self):
        b=json.loads(self.rfile.read(int(self.headers["Content-Length"]))); txt="\n".join(m["content"] if isinstance(m["content"],str) else json.dumps(m["content"]) for m in b["messages"] if m["role"]=="user")
        # the parent program is the one under "to Fix" / "Current program"; other programs are inspirations
        i=max(txt.rfind("# Current program"),txt.rfind("Program to Fix")); m=re.search(r"PARAMS = (\[[^\]]*\])",txt[max(i,0):])
        with lock: p=[x+rnd.gauss(0,.15) for x in json.loads(m.group(1))]
        code=PROG.replace("@@",json.dumps(p)); c=f"<NAME>\nperturb\n</NAME>\n<DESCRIPTION>\nperturb\n</DESCRIPTION>\n<CODE>\n```python\n{code}\n```\n</CODE>"
        r=json.dumps(dict(id="x",object="chat.completion",created=0,model="stub",choices=[dict(index=0,finish_reason="stop",message=dict(role="assistant",content=c))],usage=dict(prompt_tokens=1,completion_tokens=1,total_tokens=2))).encode()
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(r))); self.end_headers(); self.wfile.write(r)
PROG="# EVOLVE-BLOCK-START\nPARAMS = @@\n# EVOLVE-BLOCK-END\n"
EVAL='''
def evaluate(path):
    ns = {}
    exec(open(path).read(), ns)
    return {"combined_score": 10.0 - sum((x - 1.0) ** 2 for x in ns["PARAMS"]), "validity": 1.0}
'''
srv=http.server.ThreadingHTTPServer(("127.0.0.1",0),H); threading.Thread(target=srv.serve_forever,daemon=True).start()
br=next(n.value.value for n in ast.walk(ast.parse(open(bridge_file).read())) if isinstance(n,ast.AugAssign) and getattr(n.target,"id","")=="eval_str")
from shinka.core import AsyncEvolutionRunner,EvolutionConfig
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig
import numpy as np; np.random.seed(seed); random.seed(seed)
os.makedirs(out,exist_ok=True); ev=os.path.join(out,"ev.py"); open(ev,"w").write(EVAL)
evo=EvolutionConfig(num_generations=gens,results_dir=out,job_type="local",language="python",llm_models=[f"local/stub@http://127.0.0.1:{srv.server_port}/v1"],patch_types=["full"],patch_type_probs=[1.0],max_parallel_jobs=4,max_patch_resamples=3,max_patch_attempts=3,embedding_model=None,meta_rec_interval=None,llm_kwargs=dict(temperatures=[0.7],max_tokens=4096))
# database settings = SkyDiscover's shinkaevolve_default.yaml
db=DatabaseConfig(num_islands=5,archive_size=20,parent_selection_strategy="weighted",parent_selection_lambda=10.0,elite_selection_ratio=.3,num_archive_inspirations=4,num_top_k_inspirations=2,migration_interval=5,migration_rate=.1,island_elitism=True)
r=AsyncEvolutionRunner(evo_config=evo,job_config=LocalJobConfig(eval_program_path=ev),db_config=db,init_program_str=PROG.replace("@@",json.dumps([0.0]*D)),evaluate_str=EVAL+br,verbose=True)
asyncio.run(r.run())
P=[p for p in r.db.get_all_programs()]; P.sort(key=lambda p:(p.generation,p.timestamp))
s=[p.combined_score for p in P if p.generation>0]
json.dump(dict(arm=arm,seed=seed,scores=s,correct=sum(bool(p.correct) for p in P),n=len(P)),open(os.path.join(out,"run.json"),"w"))
print("DONE",arm,seed,len(s),"correct",sum(bool(p.correct) for p in P),"best",max(s)); os._exit(0)
