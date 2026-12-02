"""Offline tests of the LLM plumbing with fake Claude and fake Ollama backends (no key, no server needed)."""
import json, types
import pandas as pd
import core, llm_agents as L


def blk(**kw): return types.SimpleNamespace(**kw)


class FakeMessages:
    def __init__(self, script): self.script, self.i, self.seen = script, 0, []
    def create(self, **kw):
        self.seen.append(kw); r = self.script[self.i]; self.i += 1
        return blk(content=r, usage=blk(input_tokens=900, output_tokens=120))


class FakeClient:
    def __init__(self, script): self.messages = FakeMessages(script)


data = core.load("data")
as_of = pd.Timestamp("2026-11-21")
k, _ = core.validate(data["kpi"], data["stops"])
flags = core.detect(k, as_of)
ep = [e for e in core.build_episodes(flags) if max(e.dates) == as_of][0]
T = core.Tools(data, as_of)
FINAL = {"status": "issue", "claim": "Wet batch P-2647 from Supplier B went on the line on the first bad day.",
         "evidence": ["Batch P-2647 moisture 0.11% vs normal 0.03% (3.7x)", "Lab measured 0.45% at the extruder"],  # 0.45 invented
         "signals": ["material:high_moisture", "timing_match", "material:new_supplier", "defect:bubbles"]}         # defect:* not Supply's

# ---------- 1. Claude backend
L.USAGE.__init__()
script = [[blk(type="text", text="Let me look."),
           blk(type="tool_use", id="t1", name="get_batches_for_line", input={"line": "Line 2", "date_from": "2026-11-21", "date_to": "2026-11-21"}),
           blk(type="tool_use", id="t2", name="get_batch_norms", input={}),
           blk(type="tool_use", id="t3", name="get_downtime_log", input={"line": "Line 2", "date_from": "2026-11-21", "date_to": "2026-11-21"})],
          [blk(type="tool_use", id="t4", name="report_finding", input=FINAL)]]
sc = L.Settings(provider="claude", model="claude-sonnet-5-5", temperature=0.1, top_k=40)
c = FakeClient(script)
f = L.run_agent("Supply", T, ep, flags, settings=sc, client=c)
kw = c.messages.seen[0]
assert kw["temperature"] == 0.1 and kw["top_k"] == 40 and kw["max_tokens"] == 1200, kw.keys()
assert f.signals == ["material:high_moisture", "timing_match", "material:new_supplier"]
assert any("0.45" in u for u in f.unverified) and not any("0.11" in u for u in f.unverified)
assert [x["tool"] for x in f.tool_calls if x.get("blocked")] == ["get_downtime_log"]
assert L.USAGE.calls == 2 and L.USAGE.input_tokens == 1800, L.USAGE
print("claude backend: ok | mode", f.mode, "| tokens", L.USAGE.total)

# ---------- 2. Ollama (local) backend
L.USAGE.__init__()
sent = []
def fake_post(url, payload, timeout=180):
    sent.append((url, payload)); n = len(sent)
    if n == 1:
        return {"message": {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "get_batches_for_line", "arguments": {"line": "Line 2", "date_from": "2026-11-21", "date_to": "2026-11-21"}}},
            {"function": {"name": "get_batch_norms", "arguments": "{}"}}]}, "prompt_eval_count": 700, "eval_count": 60}
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "report_finding", "arguments": json.dumps(FINAL)}}]},
            "prompt_eval_count": 1500, "eval_count": 140}
so = L.Settings(provider="ollama", model="qwen2.5:7b-instruct", temperature=0.0, top_p=0.8, top_k=20, max_tokens=800)
f2 = L.run_agent("Supply", T, ep, flags, settings=so, post=fake_post)
url, p0 = sent[0]
assert url.endswith("/api/chat") and p0["options"] == {"temperature": 0.0, "num_predict": 800, "num_ctx": 8192, "top_p": 0.8, "top_k": 20}, p0["options"]
assert [t["function"]["name"] for t in p0["tools"]][-1] == "report_finding"
roles = [m["role"] for m in sent[1][1]["messages"]]
assert roles == ["system", "user", "assistant", "tool", "tool"], roles
assert f2.signals == f.signals and f2.mode == "llm:ollama"
assert L.USAGE.total == 700 + 60 + 1500 + 140
print("ollama backend: ok | options", p0["options"], "| tokens", L.USAGE.total)

# ---------- 3. Token budget -> rule-based fallback for every agent
L.USAGE.__init__()
L.USAGE.input_tokens = 10_000
tight = L.Settings(provider="ollama", daily_token_budget=5_000)
rep = core.analyze(data, as_of, agent_runner=L.make_runner(tight, post=fake_post))
it = rep["episodes"][0]
assert all(x.mode == "rules" for x in it["findings"]) and "budget" in it["findings"][0].evidence[-1]
print("budget fallback: ok |", it["findings"][0].evidence[-1])

# ---------- 4. Judge cannot accept a cause without its required evidence
judge_json = {"ranking": [{"cause": "Inexperienced operator", "verdict": "accepted", "confidence": "Low", "reasoning": "x"}],
              "follow_up_questions": [], "manager_summary": {"what_happened": "a", "likely_cause": "b", "what_to_check": ["c"]}}
rep = core.analyze(data, as_of)
it = rep["episodes"][0]
j = L.run_judge(it["episode"], it["findings"], it["causes"], settings=sc,
                client=FakeClient([[blk(type="text", text="```json\n" + json.dumps(judge_json) + "\n```")]]))
assert j["agrees_with_gate"] is False and "required evidence is missing" in j["gate_override_blocked"]
jo = L.run_judge(it["episode"], it["findings"], it["causes"], settings=so,
                 post=lambda u, p, timeout=180: {"message": {"content": json.dumps({**judge_json, "ranking": [{"cause": "Wet raw-material batch", "verdict": "accepted"}]})}, "prompt_eval_count": 1, "eval_count": 1})
assert jo["agrees_with_gate"] is True
print("judge gate: ok (claude + ollama)")
print("ALL MOCK TESTS PASSED")
