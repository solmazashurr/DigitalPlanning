"""
KnowWhy - decision support for the plant's morning meeting.
Run:  streamlit run app.py
Agents: a local open-weight model through Ollama (default), Claude API (optional), or rule-based agents.
"""
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import core
import llm_agents

st.set_page_config(page_title="KnowWhy", page_icon=str(Path(__file__).parent / "assets" / "favicon-64.png"), layout="wide")
HERE = Path(__file__).parent
KB = core.KnowledgeBase(HERE / "knowledge_base.json")
AGENT_COLOR = {"Maintenance": "#257de0", "Supply": "#f47230", "Quality": "#00a383", "Shift & staff": "#b07800"}


@st.cache_data
def demo():
    return core.load(HERE / "data")


def from_upload(files):
    data = {}
    for key, prefix in core.FILES.items():
        f = next((x for x in files if x.name.startswith(prefix)), None)
        if f is not None:
            data[key] = core._read(f)
    for key in ("stops", "lab", "shift"):
        if key in data:
            data[key]["Note"] = data[key]["Note"].fillna("").astype(str)
    return data


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    up = st.file_uploader("Your data: 5 Excel files named 1_... to 5_... (same columns as the demo files)",
                          type="xlsx", accept_multiple_files=True)
    data = demo()
    if up:
        cand = from_upload(up)
        problems = core.check_schema(cand)
        if problems:
            st.error("Cannot use the uploaded files:\n\n- " + "\n- ".join(problems) + "\n\nShowing demo data instead.")
        else:
            data = cand
            st.success("Using your files.")
    days = sorted(data["kpi"]["Date"].unique())
    as_of = pd.Timestamp(st.select_slider("Results of which day? (the meeting is the next morning)", options=days,
                                          value=days[-1], format_func=lambda d: pd.Timestamp(d).strftime("%d.%m")))
    st.caption("Demo days: 15.11 power outage · 19.11 data error · 21.11 wet material · "
               "25.11 early warning · 26.11 pump failure · 30.11 new operator")
    margin = st.number_input("Margin per tonne (AZN), for the loss estimate", 10.0, 5000.0, core.MARGIN_AZN_PER_T, 10.0)
    st.divider()
    st.subheader("AI agents")
    mode = st.radio("Where the agents run", ["Local model (Ollama)", "Claude API", "Rule-based only"],
                    help="Local: an open-weight model on your own server, data never leaves the site. "
                         "Claude: optional cloud model. Rule-based: no AI model at all.")
    S = llm_agents.Settings()
    if mode != "Rule-based only":
        S.provider = "ollama" if mode.startswith("Local") else "claude"
        S.model = st.text_input("Model", S.model if S.provider == "ollama" else "claude-sonnet-5-5")
        if S.provider == "ollama":
            S.ollama_url = st.text_input("Ollama address", S.ollama_url)
        S.temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05, help="Low = factual and repeatable.")
        S.top_k = st.slider("Top-k", 1, 100, 40, help="Sample only among the k most likely next tokens.")
        if S.provider == "ollama":
            S.top_p = st.slider("Top-p", 0.1, 1.0, 0.9, 0.05)
        else:
            S.top_p = None
        S.max_tokens = st.number_input("Max tokens per reply", 200, 4000, 1200, 100)
        S.daily_token_budget = st.number_input("Daily token budget", 10_000, 5_000_000, 400_000, 10_000)
        if S.provider == "claude":
            S.usd_per_m_input = st.number_input("USD per 1M input tokens (from your price list)", 0.0, 100.0, 0.0, 0.5)
            S.usd_per_m_output = st.number_input("USD per 1M output tokens", 0.0, 200.0, 0.0, 0.5)
        llm_ok = llm_agents.available(S)
        if not llm_ok:
            st.caption("Model not reachable" + (" (is Ollama running?)" if S.provider == "ollama" else " (ANTHROPIC_API_KEY?)")
                       + ": rule-based agents answer instead.")
    else:
        llm_ok = False

# ---------------------------------------------------------------- analysis (LLM results cached per day)
use_llm = mode != "Rule-based only" and llm_ok
key = (f"{as_of:%Y%m%d}", use_llm, S.provider, S.model, S.temperature, S.top_k, S.top_p, id(data))
if "cache" not in st.session_state:
    st.session_state.cache = {}
if key not in st.session_state.cache:
    with st.spinner("Agents are investigating..." if use_llm else "Analysing..."):
        llm_agents.USAGE.__init__()
        runner = llm_agents.make_runner(S) if use_llm else None
        rep = core.analyze(data, as_of, margin=margin, agent_runner=runner, kb=KB)
        for it in rep["episodes"]:
            it["judge"] = None
            if use_llm:
                try:
                    it["judge"] = llm_agents.run_judge(it["episode"], it["findings"], it["causes"], settings=S)
                except Exception as exc:
                    it["judge"] = {"error": str(exc)}
        rep["usage"] = (llm_agents.USAGE.calls, llm_agents.USAGE.input_tokens, llm_agents.USAGE.output_tokens,
                        llm_agents.USAGE.cost_usd(S) if use_llm else 0.0)
        st.session_state.cache[key] = rep
rep = st.session_state.cache[key]
k = rep["k"]

# ---------------------------------------------------------------- header
st.image(str(HERE / "assets" / "knowwhy-logo.png"), width=260)
st.caption(f"Know why. Decide right. · Morning meeting {as_of + pd.Timedelta(days=1):%d.%m.%Y} · results of {as_of:%d.%m} · "
           f"agents: {('local model ' + S.model) if use_llm and S.provider == 'ollama' else ('Claude ' + S.model) if use_llm else 'rule-based'}")
calls, tin, tout, usd = rep.get("usage", (0, 0, 0, 0.0))
if use_llm:
    st.caption(f"AI usage for this report: {calls} calls · {tin:,} input + {tout:,} output tokens"
               + (f" · ≈ ${usd:.3f}" if S.provider == "claude" and usd else " · no per-token cost (local model)" if S.provider == "ollama" else ""))
p = rep["plant"]
c = st.columns(5)
c[0].metric("Plant output", f"{p['today']:.1f} t", f"{(p['today'] - p['base']) / p['base']:+.0%} vs 7-day median")
c[1].metric("KPI drops", len(rep["episodes"]))
c[2].metric("Early warnings", len(rep["warnings"]))
c[3].metric("Data errors", len(rep["errors"]))
c[4].metric("Estimated loss", f"{sum(i['loss_azn'] for i in rep['episodes']):,} AZN")

with st.expander("How it works", expanded=False):
    st.markdown("""
1. **Data check**: is every number physically possible? (a typo is not a crisis)
2. **Detection**: each line and shift vs its own last 7 days; planned changeovers are excluded.
3. **Department agents**: Maintenance, Supply, Quality, Shift & staff. Each can only use its own department's tools and must report signals from a fixed list. They run on a local model (Ollama), on Claude, or as rules.
4. **Judge**: a cause is accepted only if its *required* evidence was found; score = 40 + 12 × supporting signals + 8 × confirming departments − 30 × contradictions.
5. **Report**: what happened, likely cause, what to check first, questions to ask, loss in AZN. The manager decides; confirmed causes go into the plant's knowledge base.

Aligned with ISO/IEC 42001 principles: evidence trail for every conclusion, human confirmation, number grounding, data access limited per agent, logged AI usage.
""")

# ---------------------------------------------------------------- chart
fig = make_subplots(rows=1, cols=k["Line"].nunique(), subplot_titles=sorted(k["Line"].unique()))
for i, line in enumerate(sorted(k["Line"].unique()), 1):
    g = k[(k["Line"] == line) & (k["Date"] <= as_of)]
    for sh, dash in (("Day", "solid"), ("Night", "dot")):
        s = g[(g["Shift"] == sh) & g["_valid"]].sort_values("Date")
        fig.add_trace(go.Scatter(x=s["Date"], y=s["Output (t)"], name=f"{sh} shift", legendgroup=sh, showlegend=i == 1,
                                 line=dict(color="#333" if sh == "Day" else "#888", width=2, dash=dash),
                                 hovertemplate=f"{line}, {sh}<br>%{{x|%d.%m}}: %{{y:.2f}} t<extra></extra>"), row=1, col=i)
    fl = [f for f in rep["flags"] if f["Line"] == line]
    if fl:
        fig.add_trace(go.Scatter(x=[f["Date"] for f in fl], y=[f["row"]["Output (t)"] for f in fl], mode="markers",
                                 name="Detected drop", legendgroup="d", showlegend=not any(t.name == "Detected drop" for t in fig.data),
                                 marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color="#e8251a", width=2.5))), row=1, col=i)
fig.update_layout(height=280, margin=dict(l=10, r=10, t=36, b=10), legend=dict(orientation="h", y=-0.2),
                  plot_bgcolor="rgba(0,0,0,0)")
fig.update_yaxes(gridcolor="rgba(128,128,128,.15)")
fig.update_xaxes(tickformat="%d.%m")
st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- banners
for w in rep["warnings"]:
    st.warning("**Early warning.** " + w["text"] + "\n\n" + "\n".join(f"- {n}" for n in w["notes"]), icon="🔔")
for e in rep["errors"]:
    st.warning("**Data check.** " + e["text"], icon="⚠️")
if p["corrected"]:
    st.info(f"After fixing the data error, plant output is ~{p['corrected']:.1f} t: no real drop.")
for cmsg in rep["common"]:
    st.info("**Plant-wide event.** " + cmsg, icon="ℹ️")
if not rep["episodes"]:
    st.success("No significant KPI drop. No meeting needed for today's results.", icon="✅")

with st.expander("Detection table: every line and shift vs its usual level"):
    st.dataframe(pd.DataFrame(rep["detection"]), hide_index=True, width="stretch")

# ---------------------------------------------------------------- episodes
for n, it in enumerate(rep["episodes"]):
    ep = it["episode"]
    st.divider()
    st.subheader(f"🔴 {ep.label}")
    a, b, c3 = st.columns([1, 1.5, 1.3])
    with a:
        st.markdown("#### 1. What happened?")
        st.metric("Output vs expected", f"{ep.actual['out']:.1f} t", f"{ep.drop_pct:+.0%} (expected ~{ep.base['out']:.1f} t)")
        st.markdown(f"Loss **{ep.loss_t:.1f} t ≈ {it['loss_azn']:,} AZN** (at {margin:.0f} AZN/t)")
        for name, v in sorted(ep.breakdown.items(), key=lambda x: -x[1]):
            st.progress(min(1.0, v), text=f"{name}: {v:.0%}")
    with b:
        st.markdown("#### Department agents")
        for f in it["findings"]:
            icon = "🟠" if f.cause_hint else "⚪"
            with st.expander(f"{icon} **{f.agent}** ({f.mode}) — {f.claim}", expanded=bool(f.cause_hint)):
                st.caption(f"Question: {core.AGENTS[f.agent]['question']} · Data: {core.AGENTS[f.agent]['file']}")
                for e in f.evidence:
                    st.markdown(f"- {e}")
                if f.signals:
                    st.caption("Signals sent to the judge: " + ", ".join(core.SIGNALS[s][1] for s in f.signals))
                if f.tool_calls:
                    st.caption("Tool calls: " + " → ".join(
                        f"{'⛔ ' if x.get('blocked') else ''}{x['tool']}({', '.join(f'{k2}={v}' for k2, v in x['input'].items())})"
                        for x in f.tool_calls))
                for u in f.unverified:
                    st.warning("Unverified number: " + u, icon="🔍")
    with c3:
        st.markdown("#### 2. Likely cause (judge)")
        for cz in it["causes"]:
            if cz["accepted"]:
                by = sorted({x for s in cz["needs"] + cz["supports"] for x in s["by"]})
                st.markdown(f"**{cz['cause']}** — {cz['level']} ({cz['score']}/100)  \nConfirmed by: {', '.join(by)}")
                st.caption(f"40 + 12×{cz['n_sup']} + 8×{cz['n_agents']}" + (f" − 30×{cz['n_con']}" if cz['n_con'] else "")
                           + f" = {cz['raw']}" + (" → 95 cap" if cz['raw'] > 95 else ""))
        rej = [cz["cause"] for cz in it["causes"] if not cz["accepted"]]
        st.caption("Ruled out (required evidence missing): " + ", ".join(rej))
        j = it.get("judge")
        if j and "error" not in j:
            st.markdown("**Claude judge:** " + j["manager_summary"]["likely_cause"])
            if not j.get("agrees_with_gate"):
                st.warning(j.get("gate_override_blocked") or "The LLM judge ranked causes differently from the evidence gate. Review.")
        elif j:
            st.caption(f"LLM judge unavailable: {j['error'][:100]}")
        st.markdown("#### 3. What to check")
        st.markdown("\n".join(f"{i}. {x['text']} *(~{x['minutes']} min)*" for i, x in enumerate(it["checks"][:4], 1)))
        if it["questions"]:
            st.markdown("**Questions to ask**")
            for q in it["questions"]:
                st.markdown(f"- *{q['to']}:* {q['question']}")
        if it["seen_before"]:
            s0 = it["seen_before"][0]
            st.info(f"Seen before: {s0['date']} {s0['line']} — '{s0['cause']}' (similarity {s0['similarity']:.0%})")
        top = next((cz for cz in it["causes"] if cz["accepted"]), None)
        if top:
            if st.button("✔ Cause confirmed by the foreman", key=f"ok{n}{as_of:%d}"):
                KB.add(min(ep.dates), ep.line, top["cause"], {s for f in it["findings"] for s in f.signals})
                st.success("Saved to the plant's knowledge base. Similar cases will be recognised next time.")

st.divider()
st.download_button("Download the morning report (.txt)", core.render_text(rep, margin), file_name=f"knowwhy_{as_of:%Y%m%d}.txt")
