"""
Demo data generator: a fictional polyethylene (PE) pipe plant.
3 extrusion lines, 2 shifts (Day 08-20, Night 20-08), 10-30 Nov 2026.

Hidden scenarios the system must find:
  A) 21-23.11, Line 2: wet raw-material batch P-2647 from a new supplier -> bubble defects,
     slower speed, stops logged as "Other".
  B) 26.11 night, Line 1: vacuum pump fails (270 min). Early warnings were logged on
     24.11 and 25.11 but nobody acted on them.
  C) 28-30.11 night, Line 3: experienced operator on leave, a new operator replaces him ->
     wall-thickness defects, slower speed.
  Trap 1) 19.11 day, Line 3: output typed as 0.38 instead of 3.8 (data-entry error).
  Trap 2) 15.11 day: city power outage, all lines 25 min at the same time (external cause).
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

dates = pd.date_range("2026-11-10", "2026-11-30", freq="D")
LINES = {"Line 1": 6.0, "Line 2": 5.0, "Line 3": 4.0}  # plan per shift, tonnes
SHIFTS = ["Day", "Night"]
SHIFT_MIN = 720

# ---------- Shift roster ----------
OPERATORS = {
    ("Line 1", "Day"): ("Rashad Aliyev", 84), ("Line 1", "Night"): ("Tural Mammadov", 52),
    ("Line 2", "Day"): ("Farid Hasanov", 61), ("Line 2", "Night"): ("Orkhan Guliyev", 38),
    ("Line 3", "Day"): ("Samir Babayev", 70), ("Line 3", "Night"): ("Kamran Mustafayev", 96),
}

# ---------- Material batches ----------
batches = [
    # batch, supplier, received, moisture %, MFI, line, from, to
    ("P-2631", "Supplier A", "2026-11-06", 0.03, 0.42, "Line 1", "2026-11-10", "2026-11-18"),
    ("P-2632", "Supplier A", "2026-11-06", 0.02, 0.41, "Line 2", "2026-11-10", "2026-11-14"),
    ("P-2633", "Supplier A", "2026-11-07", 0.03, 0.43, "Line 3", "2026-11-10", "2026-11-19"),
    ("P-2639", "Supplier A", "2026-11-13", 0.02, 0.42, "Line 2", "2026-11-15", "2026-11-20"),
    ("P-2641", "Supplier A", "2026-11-16", 0.03, 0.42, "Line 1", "2026-11-19", "2026-11-30"),
    ("P-2644", "Supplier A", "2026-11-17", 0.02, 0.44, "Line 3", "2026-11-20", "2026-11-30"),
    ("P-2647", "Supplier B", "2026-11-20", 0.11, 0.47, "Line 2", "2026-11-21", "2026-11-23"),
    ("P-2652", "Supplier A", "2026-11-22", 0.03, 0.42, "Line 2", "2026-11-24", "2026-11-30"),
]
df_batch = pd.DataFrame(batches, columns=[
    "Batch", "Supplier", "Received", "Moisture (%)", "MFI (g/10min)",
    "Line", "Used from", "Used to"])
for c in ["Received", "Used from", "Used to"]:
    df_batch[c] = pd.to_datetime(df_batch[c]).dt.date


def batch_for(line, d):
    for b in batches:
        if b[5] == line and pd.Timestamp(b[6]) <= d <= pd.Timestamp(b[7]):
            return b[0]
    return None


NORMAL_REASONS = [
    ("Size changeover (planned)", (40, 70)),
    ("Material loading", (10, 20)),
    ("Cutter blade change", (10, 25)),
    ("Other", (5, 20)),
]

kpi_rows, stop_rows, lab_rows, shift_rows = [], [], [], []

for d in dates:
    day = d.strftime("%d.%m")
    for line, plan in LINES.items():
        for sh in SHIFTS:
            stops = []      # (reason, min, note)
            speed = rng.normal(0.96, 0.015)
            scrap_rate = max(0.006, rng.normal(0.015, 0.003))
            defect = rng.choice(["Surface scratch", "Ovality", "Wall thickness"], p=[0.5, 0.25, 0.25])
            lab_note = ""
            op, staj = OPERATORS[(line, sh)]

            # normal dayanmalar
            for _ in range(rng.choice([0, 1, 1, 2])):
                reason, (lo, hi) = NORMAL_REASONS[rng.choice(len(NORMAL_REASONS), p=[0.2, 0.35, 0.25, 0.2])]
                stops.append((reason, int(rng.integers(lo, hi)), ""))

            # Trap 2: power outage 15.11 day, all lines
            if day == "15.11" and sh == "Day":
                stops.append(("Power outage", 25, "Grid voltage lost, whole shop"))

            # Scenario A: wet material, Line 2, 21-23.11
            if line == "Line 2" and day in ("21.11", "22.11", "23.11"):
                speed = rng.normal(0.84, 0.015)
                scrap_rate = rng.normal(0.072, 0.008)
                defect = "Bubbles (voids)"
                lab_note = "Bubbles on the inner pipe surface"
                stops.append(("Other", int(rng.integers(55, 80)), "screen filter clogging often"))
                if sh == "Night":
                    stops.append(("Other", int(rng.integers(30, 45)), ""))

            # Scenario B: vacuum pump, Line 1
            if line == "Line 1":
                if day == "24.11" and sh == "Day":
                    stops.append(("Other", 15, "vacuum pump making noise, checked"))
                if day == "25.11" and sh == "Night":
                    stops.append(("Technical failure", 20, "vacuum pressure dropped, pump restarted"))
                    scrap_rate = 0.024; defect = "Ovality"
                if day == "26.11" and sh == "Night":
                    stops = [("Technical failure", 270, "vacuum pump failed, spare pump installed")]
                    scrap_rate = 0.055; defect = "Ovality"
                    lab_note = "Ovality out of spec before the stop"
                if day == "27.11" and sh == "Day":
                    speed = 0.92

            # Scenario C: new operator, Line 3 night, 28-30.11
            if line == "Line 3" and sh == "Night" and day in ("28.11", "29.11", "30.11"):
                op, staj = "Elvin Gasimov", 0
                speed = rng.normal(0.85, 0.012)
                scrap_rate = rng.normal(0.05, 0.004)
                defect = "Wall thickness"
                stops.append(("Dimension adjustment", int(rng.integers(55, 70)), "adjusting wall thickness"))

            down = sum(s[1] for s in stops)
            gross = plan * (SHIFT_MIN - down) / SHIFT_MIN * speed
            scrap_kg = round(gross * 1000 * scrap_rate)
            good = round(gross - scrap_kg / 1000, 2)

            entered = good
            # Trap 1: data-entry error
            if line == "Line 3" and day == "19.11" and sh == "Day":
                entered = round(good / 10, 2)

            kpi_rows.append({"Date": d.date(), "Shift": sh, "Line": line, "Plan (t)": plan,
                             "Output (t)": entered, "Downtime (min)": down, "Scrap (kg)": scrap_kg})

            hour0 = 8 if sh == "Day" else 20
            t = hour0 * 60 + int(rng.integers(30, 120))
            for reason, mins, note in stops:
                if reason == "Power outage":
                    t = 13 * 60 + 20
                start = (pd.Timestamp(d) + pd.Timedelta(minutes=t))
                stop_rows.append({"Date": d.date(), "Shift": sh, "Line": line,
                                  "Start": start.strftime("%H:%M"), "Duration (min)": mins,
                                  "Reason": reason, "Note": note})
                t += mins + int(rng.integers(60, 180))

            lab_rows.append({"Date": d.date(), "Shift": sh, "Line": line,
                             "Batch": batch_for(line, d), "Scrap (kg)": scrap_kg,
                             "Main defect": defect, "Note": lab_note})
            shift_rows.append({"Date": d.date(), "Shift": sh, "Line": line,
                               "Operator": op, "Tenure (months)": staj,
                               "Note": "Kamran Mustafayev on leave" if staj == 0 else ""})

files = {
    "1_daily_kpis.xlsx": pd.DataFrame(kpi_rows),
    "2_downtime_log_maintenance.xlsx": pd.DataFrame(stop_rows),
    "3_material_batches_supply.xlsx": df_batch,
    "4_quality_lab.xlsx": pd.DataFrame(lab_rows),
    "5_shift_roster.xlsx": pd.DataFrame(shift_rows),
}
for name, df in files.items():
    path = OUT / name
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="Data")
        ws = xw.sheets["Data"]
        for col in ws.columns:
            width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 55)
    print(f"{name}: {len(df)} rows")
