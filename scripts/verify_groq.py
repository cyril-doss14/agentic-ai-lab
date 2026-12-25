#!/usr/bin/env python3
"""Groq synthetic smoke test: secret input is hidden, used only in process memory."""
import argparse, getpass, http.client, json, os, pathlib, subprocess, sys, time
ROOT=pathlib.Path(__file__).resolve().parents[1]
HOST="api.groq.com"
def request(path, key, payload=None):
    c=http.client.HTTPSConnection(HOST, timeout=45)
    try:
        c.request("GET" if payload is None else "POST", path, body=None if payload is None else json.dumps(payload), headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        r=c.getresponse(); raw=r.read()
        return r.status, json.loads(raw)
    finally: c.close()
def states(obj):
    out=[]
    if isinstance(obj,dict):
        for k,v in obj.items():
            if isinstance(v,str) and v in ("model-assisted","fallback","offline","deterministic"):
                out.append(v)
            else: out.extend(states(v))
    elif isinstance(obj,list):
        for x in obj: out.extend(states(x))
    return out
def run():
    print("Agentic AI Lab | Groq Free-tier cloud smoke test")
    print("Only fictional built-in demo data will be sent. No key saved. No billing changes.")
    key=getpass.getpass("Paste Groq API key (hidden): ").strip()
    if not key: raise ValueError("No key entered")
    status, data=request("/openai/v1/models", key)
    out={"models_endpoint_status":status,"pipeline":[]}
    if status!=200:
        print("Groq model discovery returned HTTP",status); return out
    ids={m.get("id") for m in data.get("data",[])}
    model=next((m for m in ("openai/gpt-oss-20b","openai/gpt-oss-120b","llama-3.1-8b-instant","llama-3.3-70b-versatile") if m in ids),None)
    out["model"]=model
    if not model:
        print("No expected demo model advertised by this account."); return out
    t=time.monotonic()
    status, data=request("/openai/v1/chat/completions", key, {"model":model,"messages":[{"role":"user","content":"Respond READY only."}],"temperature":0,"max_completion_tokens":64})
    out["smoke_status"]=status; out["smoke_seconds"]=round(time.monotonic()-t,3)
    out["smoke_response_present"]=bool(status==200 and data.get("choices"))
    print("Groq returned HTTP",status,"using",model)
    if status!=200: return out
    env=os.environ.copy(); env.update(MODEL_BASE_URL="https://api.groq.com/openai/v1", MODEL_API_KEY=key, MODEL_NAME=model)
    for agent in ("career","risk","incident"):
        try:
            t=time.monotonic()
            p=subprocess.run([sys.executable,"cli.py",agent,"--provider","cloud"],cwd=ROOT,env=env,capture_output=True,text=True,timeout=180)
            if p.returncode:
                result={"agent":agent,"outcome":"failed","exit_code":p.returncode}
            else:
                obj=json.loads(p.stdout)
                marks=states(obj)
                result={"agent":agent,"outcome":"model-assisted" if "model-assisted" in marks else "fallback_or_unverified","markers":sorted(set(marks)),"seconds":round(time.monotonic()-t,3)}
        except (ValueError,subprocess.TimeoutExpired,OSError):
            result={"agent":agent,"outcome":"failed_or_timed_out"}
        print(agent, result["outcome"]); out["pipeline"].append(result)
    env.pop("MODEL_API_KEY",None)
    return out
if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Groq endpoint and synthetic workflow smoke test; key is never saved.")
    parser.add_argument("--output",type=pathlib.Path,help="Optional local path for sanitized JSON results")
    args=parser.parse_args()
    try: out=run()
    except Exception as e: out={"error_type":type(e).__name__}; print("Test stopped:",type(e).__name__)
    if args.output: args.output.write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out,indent=2)); print("Finished.")
