"""Exports demo data + rule-based results for the web demo (web/index.html)."""
import json
from pathlib import Path
import pandas as pd
import core

HERE = Path(__file__).parent
data = core.load(HERE / "data")
k, _ = core.validate(data["kpi"], data["stops"])
days = sorted(k["Date"].unique())
flags_all = core.detect(k, pd.Timestamp(days[-1]))
fs = {(f["Date"], f["Line"], f["Shift"]) for f in flags_all}
fmt = lambda d: pd.Timestamp(d).strftime("%d.%m")


def recs(df, cols):
    return core._records(df, cols)


raw = {
    "kpi": recs(data["kpi"], core.REQUIRED_COLS["kpi"]),
    "stops": recs(data["stops"], core.REQUIRED_COLS["stops"]),
    "batch": recs(data["batch"], core.REQUIRED_COLS["batch"] + ["MFI (g/10min)"]),
    "lab": recs(data["lab"], core.REQUIRED_COLS["lab"]),
    "shift": recs(data["shift"], core.REQUIRED_COLS["shift"]),
}
series = [{"d": fmt(r["Date"]), "l": r["Line"], "s": r["Shift"], "v": float(r["Output (t)"]),
           "bad": bool(not r["_valid"]), "flag": (r["Date"], r["Line"], r["Shift"]) in fs} for _, r in k.iterrows()]

reports = {}
for d in days:
    d = pd.Timestamp(d)
    rep = core.analyze(data, d)
    T = core.Tools(data, d)
    check = [{"line": r["Line"], "shift": r["Shift"], "out": float(r["Output (t)"]), "down": int(r["Downtime (min)"]),
              "exp": round(float(r["_expected"]), 2), "ok": bool(r["_valid"])} for _, r in k[k["Date"] == d].iterrows()]
    eps = []
    for it in rep["episodes"]:
        ep = it["episode"]
        d0, d1 = f"{min(ep.dates):%Y-%m-%d}", f"{max(ep.dates):%Y-%m-%d}"
        before = f"{min(ep.dates) - pd.Timedelta(days=3):%Y-%m-%d}"
        seen = {
            "Maintenance": T.get_downtime_log(ep.line, before, d1),
            "Supply": T.get_batches_for_line(ep.line, before, d1),
            "Quality": T.get_quality_records(ep.line, f"{min(ep.dates) - pd.Timedelta(days=2):%Y-%m-%d}", d1),
            "Shift & staff": T.get_roster(ep.line, f"{min(ep.dates) - pd.Timedelta(days=2):%Y-%m-%d}", d1),
        }
        eps.append({"brief": ep.brief(), "label": ep.label, "loss_azn": it["loss_azn"],
                    "findings": [{"agent": f.agent, "clear": f.cause_hint is None, "claim": f.claim, "ev": f.evidence,
                                  "sig": f.signals, "seen": seen[f.agent]} for f in it["findings"]],
                    "causes": [{kk: v for kk, v in c.items() if kk != "checks"} for c in it["causes"]],
                    "checks": [{"t": c["text"], "m": c["minutes"], "c": c["cause"]} for c in it["checks"][:4]],
                    "questions": it["questions"]})
    p = rep["plant"]
    reports[fmt(d)] = {"iso": f"{d:%Y-%m-%d}", "today": round(p["today"], 1), "base": round(p["base"], 1),
                       "corr": round(p["corrected"], 1) if p["corrected"] else None, "check": check,
                       "det": rep["detection"], "errors": [e["text"] for e in rep["errors"]],
                       "common": rep["common"], "warnings": rep["warnings"], "eps": eps}

out = {"days": [fmt(x) for x in days], "series": series, "reports": reports, "raw": raw,
       "signals": {s: {"owner": o, "text": t} for s, (o, t) in core.SIGNALS.items()},
       "cmap": {c: {"needs": sorted(v["needs"]), "supports": sorted(v["supports"]), "contradicts": sorted(v["contradicts"]),
                    "checks": v["checks"], "ask": v["ask"]} for c, v in core.CAUSAL_MAP.items()},
       "planned": sorted(core.PLANNED),
       "tools": {a: [[n, d, p, r] for n, d, p, r in specs] for a, specs in core.TOOL_SPECS.items()},
       "agents": core.AGENTS, "margin": core.MARGIN_AZN_PER_T}
Path(HERE / "web").mkdir(exist_ok=True)
(HERE / "web" / "demo.json").write_text(json.dumps(out, ensure_ascii=False))
print(len(json.dumps(out)) // 1024, "KB")
