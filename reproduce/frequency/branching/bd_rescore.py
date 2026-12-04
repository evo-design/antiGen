"""Add prob_bd_obs to a finished bd_fit.py result from its saved state (antiGen NOTES s224).
args: tag month year. Prints a RES line with the old record plus prob_bd_obs (to logs/<tag>_<m>_<y>.rescore)."""
import os, sys, json
tag, mo, yr = sys.argv[1], sys.argv[2], sys.argv[3]
rec = [json.loads(l[4:]) for l in open(f"logs/{tag}_{mo}_{yr}.log") if l.startswith("RES ")][-1]
os.environ.update(TAG=tag, BASELINES="0", FULLQ="1" if rec.get("fullq") else "0", COX="1" if rec.get("cox") else "0", NOPARFOUND="1" if rec.get("noparfound") else "0", POOL="1" if rec.get("pool") else "0", STANDING=rec["standing"] if isinstance(rec.get("standing"), str) else ("1" if rec.get("standing") else "0"), AGECAP=str(rec.get("agecap", "104")),
                  PHI=str(rec["phi0"]), MU=rec["mu_mode"], FOUND=str(rec["found"]), LAM=str(rec["lam"]), SCALE=str(rec["scale"]),
                  N0=str(rec["n0"]), ANC="1" if rec["anc"] else "0")
sys.argv = ["bd_fit.py", mo, yr]
exec(open("bd_fit.py").read().split("t = time.time()\nmlr.fit")[0])
st = torch.load(f"logs/{tag}_{mo}_{yr}.pt")
m.load_state_dict({k: v.to(dev) for k, v in st.items()})
rec["prob_bd_obs"] = m.heldout_predictive(Yho, scored=obs)
rec["prob_bd_check"] = m.heldout_predictive(Yho)
print("RES", json.dumps(rec), flush=True)
