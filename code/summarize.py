"""summarize.py - one-screen status: tensor tests, train/eval loss, closed-loop success per checkpoint.
usage: python summarize.py            (writes $VQ_BASE/summary.json too)
"""
import json, os, re
from pathlib import Path

B = Path(os.environ.get("VQ_BASE", Path.home() / "VLA_Wave1"))
num = lambda s: float(s[:-1]) * {"K": 1e3, "M": 1e6, "B": 1e9}[s[-1]] if s[-1] in "KMB" else float(s)
out = {"tensor_tests": {}, "runs": {}}

print("== tensor tests")
for p in sorted((B / "tensor_tests").glob("*.json")):
    r = json.loads(p.read_text())
    it = r.get("items", {})
    short = " ".join(f"{k.split('_')[0]}:{v['status'][0]}" for k, v in it.items())
    extra = []
    for k in ("T8_resource", "Z0_zeroshot", "G4_overfit"):
        v = it.get(k, {})
        for f in ("train_peak_GiB", "exact_match", "ratio", "train_exact_match"):
            if f in v and v[f] is not None:
                extra.append(f"{f}={v[f]}")
    print(f"  {r['name']:<22} {r.get('verdict','?'):<4} {short}  {' '.join(extra)}  fails={r.get('fails')}")
    out["tensor_tests"][r["name"]] = {"verdict": r.get("verdict"), "fails": r.get("fails"), "extra": extra}

print("== runs (last train loss, eval_loss curve, closed-loop success)")
for run in sorted(p for p in (B / "runs").glob("*") if p.is_dir() and ".incomplete" not in p.name):
    log = B / "logs" / f"{run.name}.log"
    tr, ev = [], []
    if log.exists():
        for line in log.read_text(errors="ignore").splitlines():
            m = re.search(r"step:(\S+) .*? loss:([\d.]+)", line)
            if m: tr.append((num(m.group(1)), float(m.group(2))))
            m = re.search(r"step (\d+): eval_loss=([\d.]+)", line)
            if m: ev.append((int(m.group(1)), float(m.group(2))))
    if (run / "curve.json").exists():      # SoC-VQA run (train_vqa.py)
        cv = json.loads((run / "curve.json").read_text())
        bud = {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in sorted(run.glob("budget_*.json"))}
        done = (run / "final.json").exists()
        pts = [f"{h['step']}:{h['em']:.2f}" for h in cv[::max(1, len(cv) // 8)]] + ([f"{cv[-1]['step']}:{cv[-1]['em']:.2f}"] if cv else [])
        print(f"  {run.name:<28} {'DONE' if done else 'part':<4} VQA em={pts} budgets(n=1400)="
              f"{ {k: (v['em'], v['relational'], v['nonrelational']) for k, v in bud.items()} }")
        out["runs"][run.name] = {"done": done, "vqa_curve": cv, "budgets": bud}
        continue
    sc = {c.stem.replace("eval_curve_", ""): json.loads(c.read_text()) for c in sorted(run.glob("eval_curve_socreach*.json"))}
    for k, v in sc.items():
        print(f"  {run.name:<28} {k}: " + str([f"{r['step']}:s{r['true']['success']:.2f}/f{r['swap']['follow']:.2f}/h{r['swap']['habit']:.2f}" for r in v]))
    curves = {c.stem.replace("eval_curve", "") or "_default": json.loads(c.read_text()) for c in sorted(run.glob("eval_curve*.json")) if "socreach" not in c.stem}
    curve = curves.get("_default", [])
    done = (run / "final.json").exists()
    ck = sorted(int(p.name) for p in (run / "checkpoints").glob("*") if p.name.isdigit()) if (run / "checkpoints").exists() else []
    def fmt(cv):
        return [f"{c['step']}:{c['pc_success']:.0f}%/r{(c.get('avg_max_reward') or 0):.2f}" for c in cv if c.get("pc_success") is not None]
    s = {k: fmt(v) for k, v in curves.items()}
    print(f"  {run.name:<28} {'DONE' if done else 'part':<4} ckpt={ck[-1] if ck else '-':<6} "
          f"train_loss={tr[-1][1] if tr else '-'} eval_loss={[round(v,4) for _, v in ev[::max(1,len(ev)//6)]]} success(%/max_reward)={s}")
    out["runs"][run.name] = {"done": done, "last_ckpt": ck[-1] if ck else None, "train": tr, "eval_loss": ev, "closed_loop": curves, "socreach": sc}
(B / "summary.json").write_text(json.dumps(out, indent=1))
print(f"-> {B / 'summary.json'}")
