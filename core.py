"""
KnowWhy - core engine (deterministic part). Decision support for the plant's morning meeting.

Pipeline:  Data check -> Detection -> Loss breakdown -> 4 department agents -> Judge -> Report
Plus:      Early warnings (weak signals before a KPI drops), knowledge base of confirmed causes,
           loss in money, follow-up questions when evidence is missing.

Principle: numbers are computed by code. Each department agent sees ONLY its own table.
The LLM layer (llm_agents.py) uses the department TOOLS defined here, so an LLM agent can
never read another department's data, and every number it cites can be checked.
"""
from __future__ import annotations
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
import numpy as np
import pandas as pd

SHIFT_MIN = 720
BASE_DAYS = 7
DROP_THRESHOLD = 0.10          # at least 10% below the baseline
Z_THRESHOLD = -3.0             # robust z-score
PLANNED = {"Size changeover (planned)"}
MARGIN_AZN_PER_T = 150.0       # assumption, set per plant (app sidebar)

FILES = {
    "kpi": "1_", "stops": "2_", "batch": "3_", "lab": "4_", "shift": "5_",
}
REQUIRED_COLS = {
    "kpi": ["Date", "Shift", "Line", "Plan (t)", "Output (t)", "Downtime (min)", "Scrap (kg)"],
    "stops": ["Date", "Shift", "Line", "Start", "Duration (min)", "Reason", "Note"],
    "batch": ["Batch", "Supplier", "Received", "Moisture (%)", "Line", "Used from", "Used to"],
    "lab": ["Date", "Shift", "Line", "Batch", "Scrap (kg)", "Main defect", "Note"],
    "shift": ["Date", "Shift", "Line", "Operator", "Tenure (months)", "Note"],
}
DATE_COLS = {"Date", "Received", "Used from", "Used to"}

AGENTS = {
    "Maintenance": {"table": "stops", "file": "2_downtime_log_maintenance.xlsx",
                    "question": "Did equipment stop, when, and why?"},
    "Supply": {"table": "batch", "file": "3_material_batches_supply.xlsx",
               "question": "Which raw material was fed to the line, and was it within spec?"},
    "Quality": {"table": "lab", "file": "4_quality_lab.xlsx",
                "question": "Did scrap rise, and which defect dominates?"},
    "Shift & staff": {"table": "shift", "file": "5_shift_roster.xlsx",
                      "question": "Who ran the line, and did the crew change?"},
}

# Controlled vocabulary: agents (rule-based or LLM) may only report these signals.
SIGNALS = {
    "downtime:other": ("Maintenance", "most stop time logged as 'Other' (cause not recorded)"),
    "downtime:filter": ("Maintenance", "stops linked to the screen filter"),
    "downtime:adjustment": ("Maintenance", "stops for dimension adjustment"),
    "component:vacuum": ("Maintenance", "notes mention the vacuum system"),
    "component:pump": ("Maintenance", "notes mention a pump"),
    "early_warning": ("Maintenance", "same component flagged in the days before"),
    "all_lines_same_time": ("Maintenance", "all lines stopped at the same time"),
    "material:high_moisture": ("Supply", "batch moisture far above normal"),
    "material:new_supplier": ("Supply", "batch from a new / different supplier"),
    "timing_match": ("Supply", "batch start date = first bad day"),
    "recovery_match": ("Supply", "KPI recovered when the batch ended"),
    "defect:bubbles": ("Quality", "bubble (void) defects dominate"),
    "defect:ovality": ("Quality", "ovality defects dominate"),
    "defect:wall": ("Quality", "wall-thickness defects dominate"),
    "defect:surface": ("Quality", "surface scratch defects dominate"),
    "shift_specific": ("Shift & staff", "drop only on one shift, other shift normal"),
    "operator:new": ("Shift & staff", "inexperienced / replacement operator on the line"),
}

CAUSAL_MAP = {
    "Wet raw-material batch": {
        "needs": {"material:high_moisture"},
        "supports": {"defect:bubbles", "downtime:filter", "timing_match", "recovery_match",
                     "material:new_supplier", "downtime:other"},
        "contradicts": {"shift_specific"},
        "checks": [("Check whether the dryer was run for this batch", 10),
                   ("Re-test the batch moisture in the lab", 20),
                   ("Quarantine the rest of the batch until dried; raise a claim with the supplier", 15)],
        "ask": ("Supply", "Was batch moisture tested on receipt, and was the dryer used?"),
    },
    "Vacuum system failure": {
        "needs": {"component:vacuum"},
        "supports": {"component:pump", "defect:ovality", "early_warning"},
        "contradicts": set(),
        "checks": [("Inspect the vacuum pump and confirm the spare pump works", 15),
                   ("Review vacuum-pressure readings of the calibration tank", 15),
                   ("Add the pump to the preventive-maintenance plan; find out why early warnings were missed", 30)],
        "ask": ("Maintenance", "Were there any vacuum or pump issues on this line in the last few days?"),
    },
    "Inexperienced operator": {
        "needs": {"operator:new"},
        "supports": {"shift_specific", "defect:wall", "downtime:adjustment"},
        "contradicts": {"material:high_moisture"},
        "checks": [("Pair the new operator with an experienced one for 2-3 shifts", 10),
                   ("Measure wall thickness more often at the start of the shift", 10),
                   ("Compare night-shift dimension settings with the day shift", 15)],
        "ask": ("Shift & staff", "Who ran the line on the bad shifts, and how experienced are they?"),
    },
    "External cause (power, utilities)": {
        "needs": {"all_lines_same_time"},
        "supports": set(), "contradicts": set(),
        "checks": [("Confirm the outage with the utility and log it", 10)],
        "ask": ("Maintenance", "Did other lines stop at the same time?"),
    },
}

DEFECT_HINT = {
    "Bubbles (voids)": ("defect:bubbles", "usually moisture in the raw material or insufficient drying"),
    "Ovality": ("defect:ovality", "usually vacuum or cooling problems in the calibration tank"),
    "Wall thickness": ("defect:wall", "usually dimension settings or operator experience"),
    "Surface scratch": ("defect:surface", "usually wear of the calibrator or cutter"),
}
COMPONENTS = {"vacuum": "component:vacuum", "pump": "component:pump", "filter": "downtime:filter"}


# ------------------------------------------------------------------ loading & schema check
def _read(path) -> pd.DataFrame:
    df = pd.read_excel(path)
    for c in df.columns:
        if c in DATE_COLS:
            df[c] = pd.to_datetime(df[c])
    return df


def check_schema(data: dict) -> list[str]:
    problems = []
    for key, cols in REQUIRED_COLS.items():
        if key not in data:
            problems.append(f"Missing file {FILES[key]}*.xlsx")
            continue
        missing = [c for c in cols if c not in data[key].columns]
        if missing:
            problems.append(f"{FILES[key]}*.xlsx is missing columns: {', '.join(missing)}")
    return problems


def load(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    out = {}
    for key, prefix in FILES.items():
        hit = sorted(d.glob(f"{prefix}*.xlsx"))
        if hit:
            out[key] = _read(hit[0])
    for key in ("stops", "lab", "shift"):
        if key in out:
            out[key]["Note"] = out[key]["Note"].fillna("").astype(str)
    return out


# ------------------------------------------------------------------ data structures
@dataclass
class Finding:
    agent: str
    cause_hint: str | None                  # None = "my area is clear"
    claim: str
    evidence: list[str] = field(default_factory=list)
    signals: list[str] = field(default_factory=list)
    strength: float = 0.0
    mode: str = "rules"                     # "rules" or "llm"
    tool_calls: list[dict] = field(default_factory=list)
    unverified: list[str] = field(default_factory=list)


@dataclass
class Episode:
    line: str
    shifts: list[str]
    dates: list[pd.Timestamp]
    plan: float
    base: dict
    actual: dict
    drop_pct: float
    loss_t: float
    breakdown: dict

    @property
    def label(self):
        sh = "both shifts" if len(self.shifts) == 2 else f"{self.shifts[0].lower()} shift"
        return f"{self.line}, {sh}, {dates_txt(self.dates)}"

    def brief(self):
        return {"line": self.line, "shifts": self.shifts, "dates": [f"{d:%Y-%m-%d}" for d in self.dates],
                "output_t": round(self.actual["out"], 2), "expected_t": round(self.base["out"], 2),
                "change_pct": round(self.drop_pct * 100, 1), "loss_t": round(self.loss_t, 2),
                "loss_breakdown_pct": {k: round(v * 100) for k, v in self.breakdown.items()}}


def dates_txt(ds):
    ds = sorted(ds)
    return f"{ds[0]:%d.%m}" if len(ds) == 1 else f"{ds[0]:%d.%m}-{ds[-1]:%d.%m}"


# ------------------------------------------------------------------ 1. Data check
def validate(kpi: pd.DataFrame, stops: pd.DataFrame | None = None):
    """Flags physically impossible rows (e.g. almost no downtime but 90% less output) and
    computes planned-stop-adjusted output so planned changeovers don't raise false alarms."""
    k = kpi.copy()
    k["Planned (min)"] = 0
    if stops is not None:
        pl = stops[stops["Reason"].isin(PLANNED)].groupby(["Date", "Shift", "Line"])["Duration (min)"].sum()
        k["Planned (min)"] = [pl.get((r["Date"], r["Shift"], r["Line"]), 0) for _, r in k.iterrows()]
    k["_adj"] = k["Output (t)"] * SHIFT_MIN / (SHIFT_MIN - k["Planned (min)"]).clip(lower=60)
    k["_expected"] = k["Plan (t)"] * (SHIFT_MIN - k["Downtime (min)"]) / SHIFT_MIN * 0.95
    ratio = k["Output (t)"] / k["_expected"]
    bad = ratio < 0.4
    errors = []
    for _, r in k[bad].iterrows():
        fix = ""
        if 0.8 < (r["Output (t)"] * 10) / r["_expected"] < 1.2:
            fix = f" Likely a misplaced decimal point: the correct value is probably ~{r['Output (t)'] * 10:.1f} t."
        errors.append({"date": r["Date"], "line": r["Line"], "shift": r["Shift"],
                       "text": (f"{r['Date']:%d.%m} {r['Line']} ({r['Shift'].lower()} shift): output recorded as "
                                f"{r['Output (t)']} t, but downtime was only {r['Downtime (min)']} min, so about "
                                f"{r['_expected']:.1f} t was expected. This is a data-entry error, not a real drop.{fix}")})
    k["_valid"] = ~bad
    return k, errors


# ------------------------------------------------------------------ 2. Detection
def baseline(k, line, shift, date, exclude=()):
    h = k[(k["Line"] == line) & (k["Shift"] == shift) & (k["Date"] < date) & k["_valid"]]
    h = h[~h["Date"].isin(exclude)]
    return h.sort_values("Date").tail(BASE_DAYS)


def detect(k: pd.DataFrame, as_of: pd.Timestamp) -> list[dict]:
    flags = []
    for (line, shift), g in k[k["Date"] <= as_of].groupby(["Line", "Shift"]):
        for _, r in g.sort_values("Date").iterrows():
            if not r["_valid"]:
                continue
            prev = [f["Date"] for f in flags if f["Line"] == line and f["Shift"] == shift]
            h = baseline(k, line, shift, r["Date"], prev)
            if len(h) < 4:
                continue
            med = h["_adj"].median()
            mad = (h["_adj"] - med).abs().median() * 1.4826
            drop = (r["_adj"] - med) / med
            z = (r["_adj"] - med) / max(mad, 0.03 * med)
            if drop <= -DROP_THRESHOLD and z <= Z_THRESHOLD:
                flags.append({"Date": r["Date"], "Line": line, "Shift": shift, "drop": drop, "z": z,
                              "base_out": h["Output (t)"].median(), "base_down": h["Downtime (min)"].median(),
                              "base_scrap": h["Scrap (kg)"].median(), "row": r})
    return flags


def detection_table(k, as_of, flags):
    """Per line x shift comparison for one day, for display."""
    rows = []
    for _, r in k[k["Date"] == as_of].iterrows():
        if not r["_valid"]:
            rows.append({"line": r["Line"], "shift": r["Shift"], "status": "data error"}); continue
        prev = [f["Date"] for f in flags if f["Line"] == r["Line"] and f["Shift"] == r["Shift"] and f["Date"] < as_of]
        h = baseline(k, r["Line"], r["Shift"], as_of, prev)
        if len(h) < 4:
            rows.append({"line": r["Line"], "shift": r["Shift"], "status": "no baseline yet"}); continue
        med = h["_adj"].median()
        hit = any(f["Date"] == as_of and f["Line"] == r["Line"] and f["Shift"] == r["Shift"] for f in flags)
        rows.append({"line": r["Line"], "shift": r["Shift"], "today": round(float(r["_adj"]), 2),
                     "usual": round(float(med), 2), "change": round(float((r["_adj"] - med) / med), 3),
                     "status": "drop" if hit else "normal"})
    return rows


def build_episodes(flags) -> list[Episode]:
    by_line = {}
    for f in flags:
        by_line.setdefault(f["Line"], []).append(f)
    eps = []
    for line, fs in by_line.items():
        fs.sort(key=lambda f: f["Date"])
        groups, cur = [], [fs[0]]
        for f in fs[1:]:
            if (f["Date"] - cur[-1]["Date"]).days <= 1:
                cur.append(f)
            else:
                groups.append(cur); cur = [f]
        groups.append(cur)
        for g in groups:
            base_out = sum(f["base_out"] for f in g)
            act = sum(f["row"]["Output (t)"] for f in g)
            x_down = sum(f["row"]["Downtime (min)"] - f["base_down"] for f in g)
            x_scrap = sum(f["row"]["Scrap (kg)"] - f["base_scrap"] for f in g)
            plan = g[0]["row"]["Plan (t)"]
            loss = base_out - act
            l_down = max(0.0, plan * x_down / SHIFT_MIN * 0.95)
            l_q = max(0.0, x_scrap / 1000)
            l_s = max(0.0, loss - l_down - l_q)
            tot = (l_down + l_q + l_s) or 1
            eps.append(Episode(line, sorted({f["Shift"] for f in g}, key=["Day", "Night"].index),
                               sorted({f["Date"] for f in g}), plan,
                               {"out": base_out, "down": sum(f["base_down"] for f in g)},
                               {"out": act, "down": sum(f["row"]["Downtime (min)"] for f in g)},
                               (act - base_out) / base_out, loss,
                               {"Downtime": l_down / tot, "Quality (scrap)": l_q / tot, "Speed": l_s / tot}))
    return eps


# ------------------------------------------------------------------ department TOOLS
# Each agent may call only the tools of its own department. Tools return small, plain data.
def _window(df, line, date_from, date_to, shifts=None):
    m = (df["Line"] == line) & (df["Date"] >= pd.Timestamp(date_from)) & (df["Date"] <= pd.Timestamp(date_to))
    if shifts:
        m &= df["Shift"].isin(shifts)
    return df[m]


def _records(df, cols):
    out = []
    for _, r in df.iterrows():
        o = {}
        for c in cols:
            v = r[c]
            if isinstance(v, pd.Timestamp):
                v = f"{v:%Y-%m-%d}"
            elif isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (float, np.floating)):
                v = None if pd.isna(v) else round(float(v), 3)
            o[c] = v
        out.append(o)
    return out


class Tools:
    """Department tools bound to one dataset and one 'as of' date (no peeking into the future)."""

    def __init__(self, data, as_of):
        self.d = data
        self.as_of = pd.Timestamp(as_of)

    def _clip(self, date_to):
        return min(pd.Timestamp(date_to), self.as_of)

    # Maintenance
    def get_downtime_log(self, line, date_from, date_to, shifts=None):
        s = _window(self.d["stops"], line, date_from, self._clip(date_to), shifts)
        return _records(s, ["Date", "Shift", "Start", "Duration (min)", "Reason", "Note"])

    def get_downtime_baseline(self, line, before_date, shifts=None, days=BASE_DAYS):
        b = pd.Timestamp(before_date)
        s = _window(self.d["stops"], line, b - pd.Timedelta(days=days), b - pd.Timedelta(days=1), shifts)
        n_shifts = days * (len(shifts) if shifts else 2)
        unpl = s[~s["Reason"].isin(PLANNED)]
        return {"days": days, "unplanned_min_per_shift": round(unpl["Duration (min)"].sum() / n_shifts, 1),
                "by_reason_min": {k: int(v) for k, v in unpl.groupby("Reason")["Duration (min)"].sum().items()}}

    def get_all_lines_stops(self, date):
        s = self.d["stops"][self.d["stops"]["Date"] == pd.Timestamp(date)]
        return _records(s, ["Line", "Shift", "Start", "Duration (min)", "Reason"])

    # Supply
    def get_batches_for_line(self, line, date_from, date_to):
        b = self.d["batch"]
        b = b[(b["Received"] <= self.as_of) & (b["Line"] == line) &
              (b["Used from"] <= self._clip(date_to)) & (b["Used to"] >= pd.Timestamp(date_from))]
        return _records(b, ["Batch", "Supplier", "Received", "Moisture (%)", "MFI (g/10min)", "Used from", "Used to"])

    def get_batch_norms(self):
        b = self.d["batch"][self.d["batch"]["Received"] <= self.as_of]
        return {"median_moisture_pct": round(float(b["Moisture (%)"].median()), 3),
                "main_supplier": b["Supplier"].mode()[0], "batches_on_record": int(len(b))}

    # Quality
    def get_quality_records(self, line, date_from, date_to, shifts=None):
        l = _window(self.d["lab"], line, date_from, self._clip(date_to), shifts)
        return _records(l, ["Date", "Shift", "Batch", "Scrap (kg)", "Main defect", "Note"])

    def get_scrap_baseline(self, line, before_date, shifts=None, days=BASE_DAYS):
        b = pd.Timestamp(before_date)
        l = _window(self.d["lab"], line, b - pd.Timedelta(days=days), b - pd.Timedelta(days=1), shifts)
        k = _window(self.d["kpi"], line, b - pd.Timedelta(days=days), b - pd.Timedelta(days=1), shifts)
        rate = l["Scrap (kg)"].sum() / max(1, k["Output (t)"].sum() * 1000 + l["Scrap (kg)"].sum())
        return {"days": days, "scrap_rate_pct": round(rate * 100, 2),
                "usual_defects": {k2: int(v) for k2, v in l["Main defect"].value_counts().items()}}

    # Shift & staff
    def get_roster(self, line, date_from, date_to, shifts=None):
        s = _window(self.d["shift"], line, date_from, self._clip(date_to), shifts)
        return _records(s, ["Date", "Shift", "Operator", "Tenure (months)", "Note"])

    def get_usual_crew(self, line, before_date, days=BASE_DAYS):
        b = pd.Timestamp(before_date)
        s = _window(self.d["shift"], line, b - pd.Timedelta(days=days), b - pd.Timedelta(days=1))
        return {sh: g["Operator"].mode()[0] for sh, g in s.groupby("Shift")}

    def get_line_shift_output(self, line, date_from, date_to):
        """Output by shift for the agent's own line (used by the Shift agent to see if one shift
        is affected). Output is plant-wide KPI data every department sees in the morning."""
        k = _window(self.d["kpi"], line, date_from, self._clip(date_to))
        return _records(k, ["Date", "Shift", "Output (t)"])


TOOL_SPECS = {
    "Maintenance": [
        ("get_downtime_log", "Downtime log rows (date, shift, start, minutes, reason, free-text note) for one line between two dates (YYYY-MM-DD), optionally only some shifts.",
         {"line": "string", "date_from": "string", "date_to": "string", "shifts": "array"}, ["line", "date_from", "date_to"]),
        ("get_downtime_baseline", "Usual unplanned downtime per shift and minutes by reason for the days BEFORE a date, for one line.",
         {"line": "string", "before_date": "string", "shifts": "array"}, ["line", "before_date"]),
        ("get_all_lines_stops", "All stops on all lines on one date (to tell plant-wide events from line problems).",
         {"date": "string"}, ["date"]),
    ],
    "Supply": [
        ("get_batches_for_line", "Raw-material batches fed to one line between two dates: supplier, moisture %, MFI, used from/to.",
         {"line": "string", "date_from": "string", "date_to": "string"}, ["line", "date_from", "date_to"]),
        ("get_batch_norms", "Normal moisture (median of all batches) and the main supplier.", {}, []),
    ],
    "Quality": [
        ("get_quality_records", "Lab rows for one line between two dates: batch, scrap kg, main defect, lab note.",
         {"line": "string", "date_from": "string", "date_to": "string", "shifts": "array"}, ["line", "date_from", "date_to"]),
        ("get_scrap_baseline", "Usual scrap rate % and usual defect mix for the days BEFORE a date.",
         {"line": "string", "before_date": "string", "shifts": "array"}, ["line", "before_date"]),
    ],
    "Shift & staff": [
        ("get_roster", "Roster rows for one line between two dates: operator, tenure in months, note.",
         {"line": "string", "date_from": "string", "date_to": "string", "shifts": "array"}, ["line", "date_from", "date_to"]),
        ("get_usual_crew", "Usual operator per shift on one line in the days BEFORE a date.",
         {"line": "string", "before_date": "string"}, ["line", "before_date"]),
        ("get_line_shift_output", "Output by shift for one line between two dates (to see whether only one shift is affected).",
         {"line": "string", "date_from": "string", "date_to": "string"}, ["line", "date_from", "date_to"]),
    ],
}


# ------------------------------------------------------------------ 3. Rule-based agents (offline mode + cross-check)
def _ep_days(ep):
    return f"{min(ep.dates):%Y-%m-%d}", f"{max(ep.dates):%Y-%m-%d}"


def agent_maintenance(T: Tools, ep: Episode, flags) -> Finding:
    A = "Maintenance"
    d0, d1 = _ep_days(ep)
    log = pd.DataFrame(T.get_downtime_log(ep.line, d0, d1, ep.shifts))
    base = T.get_downtime_baseline(ep.line, d0, ep.shifts)
    n = len(ep.dates) * len(ep.shifts)
    unpl = log[~log["Reason"].isin(PLANNED)] if len(log) else log
    cur = (unpl["Duration (min)"].sum() / n) if len(unpl) else 0
    if cur < base["unplanned_min_per_shift"] + 30:
        return Finding(A, None, f"Unplanned downtime on {ep.line} is normal: ~{cur:.0f} min per shift "
                       f"(usually ~{base['unplanned_min_per_shift']:.0f} min).")
    ev, sig = [], []
    by = unpl.groupby("Reason")["Duration (min)"].agg(["sum", "count"]).sort_values("sum", ascending=False)
    for reason, r in by.iterrows():
        notes = [x for x in unpl[unpl["Reason"] == reason]["Note"] if str(x).strip()]
        ev.append(f"'{reason}': {int(r['sum'])} min ({int(r['count'])}x)" + (f", note: \"{notes[0]}\"" if notes else ""))
    other = by.loc["Other", "sum"] / by["sum"].sum() if "Other" in by.index else 0
    if other > 0.5:
        sig.append("downtime:other")
        ev.append(f"{other:.0%} of stop time is logged as 'Other', so the log itself does not say why.")
    text = " ".join(unpl["Note"].astype(str)).lower() + " " + " ".join(unpl["Reason"].astype(str)).lower()
    comps = [s for w, s in COMPONENTS.items() if w in text]
    sig += comps
    if "adjust" in text:
        sig.append("downtime:adjustment")
    start = min(ep.dates)
    prev = pd.DataFrame(T.get_downtime_log(ep.line, f"{start - pd.Timedelta(days=3):%Y-%m-%d}",
                                           f"{start - pd.Timedelta(days=1):%Y-%m-%d}"))
    if len(prev):
        early = [f"{r['Date'][8:10]}.{r['Date'][5:7]} {r['Shift'].lower()}: \"{r['Note']}\" ({r['Duration (min)']} min)"
                 for _, r in prev.iterrows()
                 if any(w in str(r["Note"]).lower() for w, s in COMPONENTS.items() if s in comps and w != "filter")]
        if early:
            sig.append("early_warning")
            ev.append("EARLY WARNING: the same equipment was flagged before: " + "; ".join(early))
    return Finding(A, "equipment" if any(s.startswith("component") for s in sig) else "unrecorded stops",
                   f"Unplanned downtime on {ep.line} jumped to ~{cur:.0f} min per shift "
                   f"(usually ~{base['unplanned_min_per_shift']:.0f} min).",
                   ev, sorted(set(sig)), min(1.0, (cur - base["unplanned_min_per_shift"]) / 120))


def agent_supply(T: Tools, ep: Episode, flags) -> Finding:
    A = "Supply"
    d0, d1 = _ep_days(ep)
    used = T.get_batches_for_line(ep.line, d0, d1)
    norms = T.get_batch_norms()
    if not used:
        return Finding(A, None, "No batch records found for this line and period.")
    best = None
    for b in used:
        ev, sig, sc = [], [], 0.0
        if b["Moisture (%)"] > 2 * norms["median_moisture_pct"]:
            ev.append(f"Batch {b['Batch']}: moisture {b['Moisture (%)']:.2f}% vs normal ~{norms['median_moisture_pct']:.2f}% "
                      f"({b['Moisture (%)'] / norms['median_moisture_pct']:.1f}x).")
            sig.append("material:high_moisture"); sc += 0.5
        if b["Supplier"] != norms["main_supplier"]:
            ev.append(f"Batch is from a different supplier: {b['Supplier']} (main: {norms['main_supplier']}).")
            sig.append("material:new_supplier"); sc += 0.15
        if b["Used from"] == d0:
            ev.append(f"Batch went onto the line on {b['Used from'][8:10]}.{b['Used from'][5:7]}, the first bad day.")
            sig.append("timing_match"); sc += 0.3
        if b["Used to"] == d1 and pd.Timestamp(d1) < T.as_of:
            ev.append(f"Batch ran out on {b['Used to'][8:10]}.{b['Used to'][5:7]} and output recovered the next day.")
            sig.append("recovery_match"); sc += 0.1
        if sc and (best is None or sc > best[0]):
            best = (sc, b, ev, sig)
    if best is None:
        return Finding(A, None, f"Batches in use ({', '.join(b['Batch'] for b in used)}) were within normal spec.")
    sc, b, ev, sig = best
    return Finding(A, "material", f"The drop coincides with batch {b['Batch']}.", ev, sig, min(1.0, sc))


def agent_quality(T: Tools, ep: Episode, flags) -> Finding:
    A = "Quality"
    d0, d1 = _ep_days(ep)
    cur = pd.DataFrame(T.get_quality_records(ep.line, d0, d1, ep.shifts))
    base = T.get_scrap_baseline(ep.line, d0, ep.shifts)
    rate = cur["Scrap (kg)"].sum() / max(1, ep.actual["out"] * 1000 + cur["Scrap (kg)"].sum()) * 100
    br = base["scrap_rate_pct"]
    if rate < max(1.6 * br, br + 0.8):
        return Finding(A, None, f"Scrap is normal ({rate:.1f}% vs usual {br:.1f}%).")
    defect = cur["Main defect"].mode()[0]
    s, hint = DEFECT_HINT.get(defect, ("", ""))
    ev = [f"Scrap {rate:.1f}% vs usual {br:.1f}% ({rate / br:.1f}x).", f"Main defect: '{defect}' - {hint}."]
    notes = [n for n in cur["Note"] if str(n).strip()]
    if notes:
        ev.append(f"Lab note: \"{notes[0]}\"")
    ev.append(f"Batch(es) tested: {', '.join(sorted(set(cur['Batch'].dropna())))}.")
    return Finding(A, "quality", f"Scrap rose sharply; '{defect}' dominates.", ev, [s] if s else [],
                   min(1.0, (rate - br) / 4))


def agent_shift(T: Tools, ep: Episode, flags) -> Finding:
    A = "Shift & staff"
    d0, d1 = _ep_days(ep)
    ev, sig, sc = [], [], 0.0
    if len(ep.shifts) == 1:
        other = "Night" if ep.shifts[0] == "Day" else "Day"
        if not any(f["Line"] == ep.line and f["Shift"] == other and f["Date"] in ep.dates for f in flags):
            ev.append(f"Only the {ep.shifts[0].lower()} shift dropped; the {other.lower()} shift on the same line "
                      f"(same machine, same material) was normal.")
            sig.append("shift_specific"); sc += 0.3
    roster = T.get_roster(ep.line, d0, d1, ep.shifts)
    usual = T.get_usual_crew(ep.line, d0)
    for r in roster:
        if r["Operator"] != usual.get(r["Shift"]):
            ev.append(f"Operator changed on the {r['Shift'].lower()} shift: {r['Operator']} instead of "
                      f"{usual.get(r['Shift'])} (tenure {r['Tenure (months)']} months)." + (f" Note: {r['Note']}." if r["Note"] else ""))
            if "operator:new" not in sig:
                sig.append("operator:new"); sc += 0.4 if r["Tenure (months)"] < 6 else 0.15
            break
    if "operator:new" not in sig:
        return Finding(A, None, "No crew change: the usual operators ran the line.", ev, sig, 0.0)
    return Finding(A, "staff", "The drop coincides with a crew change.", ev, sig, min(1.0, sc))


RULE_AGENTS = {"Maintenance": agent_maintenance, "Supply": agent_supply,
               "Quality": agent_quality, "Shift & staff": agent_shift}


# ------------------------------------------------------------------ 5. Judge (deterministic scoring)
def score_causes(findings: list[Finding]) -> list[dict]:
    """Transparent scoring: a cause is considered only if its REQUIRED evidence is present.
    score = 40 + 12 x supporting signals + 8 x confirming departments - 30 x contradictions (cap 95)."""
    sig_by = {}
    for f in findings:
        for s in f.signals:
            sig_by.setdefault(s, []).append(f.agent)
    signals = set(sig_by)
    out = []
    for name, rule in CAUSAL_MAP.items():
        ok = rule["needs"] <= signals
        sup, con = rule["supports"] & signals, rule["contradicts"] & signals
        agents = sorted({a for s in (rule["needs"] & signals) | sup for a in sig_by[s]})
        raw = 40 + 12 * len(sup) + 8 * len(agents) - 30 * len(con)
        score = max(5, min(95, raw)) if ok else 0
        out.append({"cause": name, "accepted": ok, "score": score, "raw": raw,
                    "level": "High" if score >= 75 else "Medium" if score >= 50 else "Low" if ok else "-",
                    "needs": [{"signal": s, "text": SIGNALS[s][1], "met": s in signals, "by": sig_by.get(s, [])}
                              for s in sorted(rule["needs"])],
                    "supports": [{"signal": s, "text": SIGNALS[s][1], "by": sig_by[s]} for s in sorted(sup)],
                    "contradicts": [{"signal": s, "text": SIGNALS[s][1], "by": sig_by[s]} for s in sorted(con)],
                    "n_sup": len(sup), "n_agents": len(agents), "n_con": len(con),
                    "checks": rule["checks"]})
    out.sort(key=lambda c: -c["score"])
    return out


def follow_up_questions(causes, findings):
    """When evidence is missing, ask the right department a specific question instead of guessing."""
    if any(c["accepted"] and c["score"] >= 75 for c in causes):
        return []
    qs = []
    for c in causes:
        if not c["accepted"] and (c["n_sup"] >= 1):
            dept, q = CAUSAL_MAP[c["cause"]]["ask"]
            qs.append({"to": dept, "question": q, "why": f"would confirm or rule out '{c['cause']}'"})
    if not qs:
        qs.append({"to": "Maintenance", "question": "Please record the real reason for every stop logged as 'Other'.",
                   "why": "the logs do not explain the drop"})
    return qs


def order_checks(causes):
    items = []
    for c in causes:
        if not c["accepted"]:
            continue
        for i, (t, m) in enumerate(c["checks"]):
            p = c["score"] / 100 * (1 - 0.15 * i)
            items.append({"text": t, "minutes": m, "cause": c["cause"], "priority": p / m})
    return sorted(items, key=lambda x: -x["priority"])


# ------------------------------------------------------------------ Early warnings (before a KPI drops)
def early_warnings(stops, as_of, active_lines=()):
    """Same component mentioned in >=2 stop notes on a line within 3 days, while the line's KPI
    has not dropped yet: raise a watch item. (On 25.11 this would have flagged the vacuum pump
    one day before it failed.)"""
    as_of = pd.Timestamp(as_of)
    w = stops[(stops["Date"] > as_of - pd.Timedelta(days=3)) & (stops["Date"] <= as_of)]
    out = []
    for line, g in w.groupby("Line"):
        if line in active_lines:
            continue
        for word in ("vacuum", "pump", "heater", "motor", "compressor", "bearing"):
            hits = g[g["Note"].str.lower().str.contains(word)]
            if len(hits) >= 2:
                out.append({"line": line, "component": word,
                            "notes": [f"{r['Date']:%d.%m} {r['Shift'].lower()}: \"{r['Note']}\" ({r['Duration (min)']} min)"
                                      for _, r in hits.iterrows()],
                            "text": f"{line}: '{word}' was flagged {len(hits)} times in the last 3 days, but output has "
                                    f"not dropped yet. Inspect it before it fails."})
                break
    return out


# ------------------------------------------------------------------ Knowledge base
class KnowledgeBase:
    def __init__(self, path):
        self.path = Path(path)
        self.items = json.loads(self.path.read_text()) if self.path.exists() else []

    def add(self, date, line, cause, signals, note=""):
        self.items.append({"date": f"{pd.Timestamp(date):%Y-%m-%d}", "line": line, "cause": cause,
                           "signals": sorted(signals), "note": note})
        self.path.write_text(json.dumps(self.items, indent=1, ensure_ascii=False))

    def similar(self, signals, min_jaccard=0.4):
        s = set(signals)
        res = []
        for it in self.items:
            o = set(it["signals"])
            j = len(s & o) / max(1, len(s | o))
            if j >= min_jaccard:
                res.append({**it, "similarity": round(j, 2)})
        return sorted(res, key=lambda x: -x["similarity"])


# ------------------------------------------------------------------ Orchestration
def common_events(stops, kpi, as_of):
    day = stops[stops["Date"] == as_of]
    n_lines = kpi["Line"].nunique()
    out = []
    for reason, g in day[~day["Reason"].isin(PLANNED | {"Other"})].groupby("Reason"):
        if g["Line"].nunique() < n_lines:
            continue
        mins = g["Start"].map(lambda t: int(str(t)[:2]) * 60 + int(str(t)[3:5]))
        if mins.max() - mins.min() <= 30:
            out.append(f"All lines had '{reason}' at the same time ({int(g['Duration (min)'].max())} min). "
                       f"This is a plant-wide external cause, not a line problem.")
    return out


def analyze(data, as_of, margin=MARGIN_AZN_PER_T, agent_runner=None, kb: KnowledgeBase | None = None):
    """Full morning analysis for one day. `agent_runner(name, tools, episode, flags)` may be an LLM
    runner; by default the rule-based agents are used."""
    as_of = pd.Timestamp(as_of)
    k, errors = validate(data["kpi"], data["stops"])
    errors = [e for e in errors if e["date"] == as_of]
    flags = detect(k, as_of)
    episodes = [e for e in build_episodes(flags) if max(e.dates) == as_of]
    T = Tools(data, as_of)
    report = {"as_of": as_of, "errors": errors, "common": common_events(data["stops"], k, as_of),
              "detection": detection_table(k, as_of, flags), "episodes": [],
              "warnings": early_warnings(data["stops"], as_of, {e.line for e in episodes})}
    for ep in episodes:
        findings = []
        for name in AGENTS:
            f, err = None, ""
            if agent_runner:
                try:
                    f = agent_runner(name, T, ep, flags)
                except Exception as exc:          # never let the morning report fail
                    f, err = None, str(exc)
            if f is None:
                f = RULE_AGENTS[name](T, ep, flags)
                if agent_runner:
                    f.evidence.append(f"(LLM agent unavailable, rule-based fallback used: {err[:80]})")
            findings.append(f)
        causes = score_causes(findings)
        report["episodes"].append({
            "episode": ep, "findings": findings, "causes": causes, "checks": order_checks(causes),
            "questions": follow_up_questions(causes, findings),
            "loss_azn": round(ep.loss_t * margin),
            "seen_before": kb.similar({s for f in findings for s in f.signals}) if kb else [],
        })
    raw = k.groupby("Date")["Output (t)"].sum()
    kc = k.copy()
    kc.loc[~kc["_valid"], "Output (t)"] = kc.loc[~kc["_valid"], "_expected"]
    corr = kc.groupby("Date")["Output (t)"].sum()
    prior = corr[corr.index < as_of].tail(BASE_DAYS)
    today = float(raw.get(as_of, np.nan))
    report["plant"] = {"today": today, "base": float(prior.median()) if len(prior) else today,
                       "corrected": float(corr.get(as_of)) if errors else None}
    report["k"] = k
    report["flags"] = flags
    return report


def render_text(report, margin=MARGIN_AZN_PER_T) -> str:
    L = [f"KnowWhy MORNING REPORT - results of {report['as_of']:%d.%m.%Y}", ""]
    p = report["plant"]
    L.append(f"Plant output: {p['today']:.1f} t (7-day median {p['base']:.1f} t, {(p['today'] - p['base']) / p['base']:+.0%}).")
    if p["corrected"]:
        L.append(f"After fixing the data error: ~{p['corrected']:.1f} t ({(p['corrected'] - p['base']) / p['base']:+.0%}) - no real drop.")
    for e in report["errors"]:
        L += ["", "DATA CHECK: " + e["text"]]
    for c in report["common"]:
        L += ["", "PLANT-WIDE EVENT: " + c]
    for w in report["warnings"]:
        L += ["", "EARLY WARNING: " + w["text"]] + ["  - " + n for n in w["notes"]]
    if not report["episodes"]:
        L += ["", "No significant KPI drop detected."]
    for it in report["episodes"]:
        ep = it["episode"]
        L += ["", f"== {ep.label} ==", "WHAT HAPPENED?",
              f"Output {ep.actual['out']:.1f} t vs expected ~{ep.base['out']:.1f} t ({ep.drop_pct:+.0%}). "
              f"Loss {ep.loss_t:.1f} t (~{it['loss_azn']:,} AZN at {margin:.0f} AZN/t margin).",
              "Loss breakdown: " + ", ".join(f"{k} {v:.0%}" for k, v in sorted(ep.breakdown.items(), key=lambda x: -x[1]) if v >= .05),
              "", "DEPARTMENT FINDINGS:"]
        for f in it["findings"]:
            L.append(f"[{'!' if f.cause_hint else ' '}] {f.agent}: {f.claim}")
            L += [f"     - {e}" for e in f.evidence]
        L += ["", "LIKELY CAUSE:"]
        acc = [c for c in it["causes"] if c["accepted"]]
        for i, c in enumerate(acc, 1):
            L.append(f"{i}. {c['cause']} - confidence {c['level']} ({c['score']}/100), confirmed by "
                     + ", ".join(sorted({a for x in c['needs'] + c['supports'] for a in x['by']})))
        if not acc:
            L.append("Not confirmed by the data yet.")
        L.append("Ruled out: " + ", ".join(c["cause"] for c in it["causes"] if not c["accepted"]))
        L += ["", "WHAT TO CHECK (in this order):"] + [f"{i}. {c['text']} (~{c['minutes']} min)" for i, c in enumerate(it["checks"][:5], 1)]
        if it["questions"]:
            L += ["", "QUESTIONS TO ASK:"] + [f"- {q['to']}: {q['question']} ({q['why']})" for q in it["questions"]]
        if it["seen_before"]:
            s = it["seen_before"][0]
            L += ["", f"SEEN BEFORE: {s['date']} {s['line']}: '{s['cause']}' (similarity {s['similarity']:.0%})"]
    return "\n".join(L)


if __name__ == "__main__":
    import sys
    d = load(Path(__file__).parent / "data")
    print(render_text(analyze(d, sys.argv[1] if len(sys.argv) > 1 else "2026-11-21")))
