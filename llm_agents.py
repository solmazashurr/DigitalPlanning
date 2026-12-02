"""
KnowWhy - LLM layer (hybrid).

Each department agent is a language model that can call ONLY its own department's tools.
Two interchangeable backends:
  * "ollama" - an open-weight model running on the plant's own server (default; data never leaves the site)
  * "claude" - Anthropic's Claude API (optional, for harder cases)

Design choices (what makes this safe enough for a plant, and auditable under ISO/IEC 42001 principles):
  1. Tool isolation    - the Supply agent physically cannot read the downtime log, etc.
  2. Controlled output - an agent must finish with `report_finding`, using signals from a fixed list (core.SIGNALS).
  3. Grounding check   - every number an agent cites is compared with the numbers its tools actually returned.
  4. Hard gate         - the LLM judge explains and ranks; only causes with their REQUIRED evidence are accepted.
  5. Fallback          - no model / API error / token budget reached -> the rule-based agent answers.
  6. Cost control      - sampling settings (temperature, top_p, top_k), max tokens and a daily token budget
                         are set by the plant, and every call's token use is logged.
"""
from __future__ import annotations
import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
import core

MAX_ROUNDS = 6


@dataclass
class Settings:
    provider: str = os.environ.get("KNOWWHY_PROVIDER", "ollama")          # "ollama" or "claude"
    model: str = os.environ.get("KNOWWHY_MODEL", "qwen2.5:7b-instruct")   # any tool-calling model
    ollama_url: str = os.environ.get("OLLAMA_URL", "http://localhost:11434")
    temperature: float = 0.1      # low: agents must be factual and repeatable
    top_p: float | None = 0.9     # nucleus sampling; for Claude left out unless set (some models take one of the two)
    top_k: int | None = 40        # sample only among the k most likely next tokens
    max_tokens: int = 1200        # cap per model reply
    num_ctx: int = 8192           # Ollama context window
    daily_token_budget: int = 400_000
    usd_per_m_input: float = 0.0  # Claude prices per million tokens, set by the user; Ollama = 0
    usd_per_m_output: float = 0.0


@dataclass
class Usage:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    log: list = field(default_factory=list)

    @property
    def total(self):
        return self.input_tokens + self.output_tokens

    def cost_usd(self, s: Settings):
        return (self.input_tokens * s.usd_per_m_input + self.output_tokens * s.usd_per_m_output) / 1e6


class BudgetExceeded(RuntimeError):
    pass


USAGE = Usage()


def available(s: Settings | None = None) -> bool:
    s = s or Settings()
    if s.provider == "claude":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False
        try:
            import anthropic  # noqa: F401
            return True
        except ImportError:
            return False
    try:
        with urllib.request.urlopen(s.ollama_url.rstrip("/") + "/api/tags", timeout=2) as r:
            return r.status == 200
    except Exception:
        return False


# ------------------------------------------------------------------ backends
def _http_post(url, payload, timeout=180):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _account(s: Settings, agent, inp, out):
    USAGE.calls += 1
    USAGE.input_tokens += inp
    USAGE.output_tokens += out
    USAGE.log.append({"agent": agent, "provider": s.provider, "in": inp, "out": out})


def _check_budget(s: Settings):
    if USAGE.total >= s.daily_token_budget:
        raise BudgetExceeded(f"daily token budget of {s.daily_token_budget:,} reached")


class ClaudeBackend:
    def __init__(self, s: Settings, client=None):
        self.s = s
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client

    def chat(self, agent, system, messages, tools):
        s = self.s
        _check_budget(s)
        kw = dict(model=s.model, max_tokens=s.max_tokens, system=system, messages=messages, temperature=s.temperature)
        if tools:
            kw["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["schema"]} for t in tools]
        if s.top_k:
            kw["top_k"] = s.top_k
        resp = self.client.messages.create(**kw)
        u = getattr(resp, "usage", None)
        _account(s, agent, getattr(u, "input_tokens", 0) or 0, getattr(u, "output_tokens", 0) or 0)
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", "") == "text")
        calls = [{"id": b.id, "name": b.name, "input": b.input} for b in resp.content if getattr(b, "type", "") == "tool_use"]
        messages.append({"role": "assistant", "content": resp.content})
        return text, calls

    def tool_results(self, messages, results):
        messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": txt,
                                                      **({"is_error": True} if err else {})} for cid, _, txt, err in results]})


class OllamaBackend:
    def __init__(self, s: Settings, post=None):
        self.s = s
        self.post = post or _http_post

    def chat(self, agent, system, messages, tools):
        s = self.s
        _check_budget(s)
        payload = {"model": s.model, "stream": False,
                   "messages": [{"role": "system", "content": system}] + messages,
                   "options": {"temperature": s.temperature, "num_predict": s.max_tokens, "num_ctx": s.num_ctx,
                               **({"top_p": s.top_p} if s.top_p else {}), **({"top_k": s.top_k} if s.top_k else {})}}
        if tools:
            payload["tools"] = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                                  "parameters": t["schema"]}} for t in tools]
        else:
            payload["format"] = "json"
        r = self.post(s.ollama_url.rstrip("/") + "/api/chat", payload)
        _account(s, agent, r.get("prompt_eval_count", 0) or 0, r.get("eval_count", 0) or 0)
        msg = r.get("message", {})
        calls = []
        for i, c in enumerate(msg.get("tool_calls") or []):
            fn = c.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"id": f"call_{len(messages)}_{i}", "name": fn.get("name", ""), "input": args or {}})
        messages.append({"role": "assistant", "content": msg.get("content", ""), **({"tool_calls": msg["tool_calls"]} if msg.get("tool_calls") else {})})
        return msg.get("content", ""), calls

    def tool_results(self, messages, results):
        for _, name, txt, _ in results:
            messages.append({"role": "tool", "content": txt, "tool_name": name})


def make_backend(s: Settings, client=None, post=None):
    return ClaudeBackend(s, client) if s.provider == "claude" else OllamaBackend(s, post)


# ------------------------------------------------------------------ tools
def _schema(props, required):
    p = {}
    for k, t in props.items():
        p[k] = {"type": "array", "items": {"type": "string", "enum": ["Day", "Night"]}} if t == "array" else {"type": t}
    return {"type": "object", "properties": p, "required": required}


def tool_defs(agent):
    own = [s for s, (owner, _) in core.SIGNALS.items() if owner == agent]
    defs = [{"name": n, "description": d, "schema": _schema(p, r)} for n, d, p, r in core.TOOL_SPECS[agent]]
    defs.append({
        "name": "report_finding",
        "description": "Finish: report your conclusion. Call exactly once, after you have looked at the data.",
        "schema": {"type": "object", "required": ["status", "claim", "evidence", "signals"], "properties": {
            "status": {"type": "string", "enum": ["issue", "clear"],
                       "description": "'issue' if your area explains part of the drop, 'clear' if it does not"},
            "claim": {"type": "string", "description": "One sentence for the plant manager"},
            "evidence": {"type": "array", "items": {"type": "string"},
                         "description": "2-5 short facts, each with the exact numbers from the tool results"},
            "signals": {"type": "array", "items": {"type": "string", "enum": own},
                        "description": "Signals that your evidence supports; empty if clear"}}}})
    return defs


SYSTEM = """You are the {agent} agent in KnowWhy, a decision-support system for a plant's morning meeting.
Your department's question: {question}
You can ONLY see your department's data, through your tools. Never guess data you did not fetch.

A KPI drop was detected:
{brief}

Work like an experienced {agent} engineer:
- Fetch the data for the affected line and dates, and compare with the days before (baseline tools).
- Decide whether your area explains the drop. Saying "my area is clear" with evidence is a valuable answer.
- Cite exact numbers from tool results. Do not invent numbers.
- Only use these signals, and only if your evidence supports them:
{signals}
Finish by calling report_finding."""


def _numbers(text):
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d[\d,]*\.?\d*", text)]


def grounding_check(evidence, tool_outputs, brief):
    pool = set()
    for t in tool_outputs + [json.dumps(brief)]:
        for n in _numbers(t):
            pool.add(round(n, 2))
    unverified = []
    for e in evidence:
        for m in re.finditer(r"(?<![\w.])(\d[\d,]*\.?\d*)\s*(x|%)?", e):
            n, unit = float(m.group(1).replace(",", "")), m.group(2)
            if unit == "x" or n in (0, 1, 2, 3) or 2020 <= n <= 2030:
                continue
            if not any(abs(n - p) <= 0.006 + 0.01 * abs(p) for p in pool):
                unverified.append(f"{m.group(0).strip()} (not in the data this agent fetched) - in: {e[:90]}")
    return unverified


def run_agent(agent, T: core.Tools, ep: core.Episode, flags, settings: Settings | None = None, client=None, post=None) -> core.Finding:
    s = settings or Settings()
    be = make_backend(s, client, post)
    own = [f"  - {k}: {d}" for k, (o, d) in core.SIGNALS.items() if o == agent]
    brief = ep.brief()
    system = SYSTEM.format(agent=agent, question=core.AGENTS[agent]["question"],
                           brief=json.dumps(brief, indent=1), signals="\n".join(own))
    messages = [{"role": "user", "content": "Investigate now. The meeting starts in 10 minutes."}]
    tools = tool_defs(agent)
    allowed = {n for n, *_ in core.TOOL_SPECS[agent]}
    calls, outputs = [], []
    for _ in range(MAX_ROUNDS):
        _, tcalls = be.chat(agent, system, messages, tools)
        results, final = [], None
        for c in tcalls:
            if c["name"] == "report_finding":
                final = c["input"]
                results.append((c["id"], c["name"], "ok", False))
                continue
            if c["name"] not in allowed:
                out = {"error": f"tool {c['name']} is not available to the {agent} agent"}
                calls.append({"tool": c["name"], "input": c["input"], "blocked": True})
                results.append((c["id"], c["name"], json.dumps(out), True))
                continue
            try:
                out = getattr(T, c["name"])(**c["input"])
            except Exception as exc:
                out = {"error": str(exc)}
            txt = json.dumps(out, ensure_ascii=False, default=str)[:12000]
            calls.append({"tool": c["name"], "input": c["input"], "rows": len(out) if isinstance(out, list) else None})
            outputs.append(txt)
            results.append((c["id"], c["name"], txt, False))
        if final is not None:
            allowed_sig = {k for k, (o, _) in core.SIGNALS.items() if o == agent}
            sig = [x for x in final.get("signals", []) if x in allowed_sig]
            ev = [str(e) for e in final.get("evidence", [])][:6]
            issue = final.get("status") == "issue" and bool(sig or ev)
            return core.Finding(agent, "llm" if issue else None, str(final.get("claim", "")), ev, sig,
                                0.7 if issue else 0.0, mode=f"llm:{s.provider}", tool_calls=calls,
                                unverified=grounding_check(ev, outputs, brief))
        if results:
            be.tool_results(messages, results)
        else:
            messages.append({"role": "user", "content": "Call report_finding now."})
    raise RuntimeError(f"{agent} agent did not finish in {MAX_ROUNDS} rounds")


def make_runner(settings: Settings | None = None, client=None, post=None):
    def runner(agent, T, ep, flags):
        return run_agent(agent, T, ep, flags, settings, client, post)
    return runner


# ------------------------------------------------------------------ Judge
JUDGE = """You are the judge in KnowWhy, a decision-support system for a plant's morning meeting. You do not read raw
data. Four department agents reported findings; a causal map says which evidence each possible cause REQUIRES and which
evidence supports or contradicts it. A deterministic gate already scored the causes.

KPI drop: {brief}

Agent findings:
{findings}

Causal map:
{cmap}

Deterministic gate result:
{gate}

Reply with ONLY a JSON object:
{{"ranking": [{{"cause": str, "verdict": "accepted"|"rejected", "confidence": "High"|"Medium"|"Low",
   "reasoning": str (1-2 sentences, cite which department's evidence)}}],
 "follow_up_questions": [{{"to": department, "question": str}}],
 "manager_summary": {{"what_happened": str, "likely_cause": str, "what_to_check": [str]}}}}
Rules: never accept a cause whose required evidence is missing. Use only facts from the findings.
Keep manager_summary short enough to read on a phone. The manager makes the decision; you support it."""


def run_judge(ep, findings, causes, settings: Settings | None = None, client=None, post=None):
    s = settings or Settings()
    be = make_backend(s, client, post)
    f_txt = json.dumps([{"agent": f.agent, "status": "issue" if f.cause_hint else "clear", "claim": f.claim,
                         "evidence": f.evidence, "signals": f.signals, "unverified_numbers": f.unverified}
                        for f in findings], indent=1, ensure_ascii=False)
    cmap = json.dumps({k: {"requires": sorted(v["needs"]), "supports": sorted(v["supports"]),
                           "contradicts": sorted(v["contradicts"])} for k, v in core.CAUSAL_MAP.items()}, indent=1)
    gate = json.dumps([{"cause": c["cause"], "accepted": c["accepted"], "score": c["score"]} for c in causes])
    messages = [{"role": "user", "content": JUDGE.format(brief=json.dumps(ep.brief()), findings=f_txt, cmap=cmap, gate=gate)}]
    text, _ = be.chat("Judge", "You support decisions with evidence. Reply with JSON only.", messages, None)
    m = re.search(r"\{.*\}", text, re.S)
    out = json.loads(m.group(0))
    gate_top = next((c["cause"] for c in causes if c["accepted"]), None)
    llm_top = next((r["cause"] for r in out.get("ranking", []) if r.get("verdict") == "accepted"), None)
    out["agrees_with_gate"] = gate_top == llm_top
    if llm_top and llm_top not in {c["cause"] for c in causes if c["accepted"]}:
        out["gate_override_blocked"] = f"The LLM judge proposed '{llm_top}', but its required evidence is missing; not accepted."
    return out
