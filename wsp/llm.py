"""LLM proposer for NAM weight-space programming.

The LLM sees P-side information only (feature names, the reference model's
importance shares and directions, its conclusions, the DSL, archive summaries and
measured feedback). It returns edit programs with a declared intent. Programs are
validated by the DSL; nothing it writes is executed as code. The API key is read
from the environment and never logged.
"""
import json, os, re, time, urllib.error, urllib.request
try:
    import fcntl      # POSIX only; used by the API client's call lock
except ImportError:
    import types
    fcntl = types.SimpleNamespace(LOCK_EX=0, LOCK_UN=0, flock=lambda *a: None)   # no cross-process lock on Windows
import numpy as np
from . import nam, nam_dsl

VOCAB = sorted(set(nam_dsl.MECHANISM.values()))


class OpenRouter:
    """OpenAI-compatible chat client. Default endpoint is OpenRouter; set
    LLM_BASE_URL (e.g. a GBCloud/OpenAI-compatible base ending in /v1) and LLM_API_KEY
    to use another provider. Keys are read from the environment only."""
    def __init__(self, model, max_tokens=4000, temperature=0.7, reasoning_effort="low", log_path=None, timeout=180):
        self.base = os.environ.get("LLM_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
        self.key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.effort, self.log_path, self.timeout = reasoning_effort, log_path, timeout
        self.calls = self.failures = self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, system, user):
        body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        if self.effort and "openrouter.ai" in self.base:
            body["reasoning"] = {"effort": self.effort}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + self.key,
                                              "User-Agent": "research-rashomon-2/1.0",
                                              "Content-Type": "application/json"})
        self.calls += 1
        t0 = time.time()
        text, err, usage = None, None, {}
        # Providers may allow one in-flight request per key (GBCloud does, and escalates
        # blocks on repeated violations), so all processes share one lock file.
        lock_path = os.environ.get("LLM_LOCK", "/tmp/llm_call.lock")
        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            for attempt in range(4):
                try:
                    r = json.load(urllib.request.urlopen(req, timeout=self.timeout))
                    text = r["choices"][0]["message"].get("content") or ""
                    usage = r.get("usage", {})
                    break
                except urllib.error.HTTPError as e:
                    body = e.read()[:300].decode("utf-8", "replace")
                    err = f"HTTP {e.code}: {body}"
                    if "quota" in body:   # daily/plan quota: retrying only escalates provider blocks
                        fcntl.flock(lf, fcntl.LOCK_UN)
                        if self.log_path:
                            with open(self.log_path, "a") as f:
                                f.write(json.dumps({"t": round(time.time() - t0, 2), "error": err}) + "\n")
                        raise RuntimeError("quota: " + err)
                    blocked = e.code in (403, 429) and ("security_policy" in body or "limit" in body or e.code == 429)
                    time.sleep(90 * (attempt + 1) if blocked else 5 * (attempt + 1))
                except Exception as e:  # network errors
                    err = f"{type(e).__name__}: {str(e)[:200]}"
                    time.sleep(5 * (attempt + 1))
            fcntl.flock(lf, fcntl.LOCK_UN)
        if text is None:
            self.failures += 1
        self.prompt_tokens += usage.get("prompt_tokens", 0)
        self.completion_tokens += usage.get("completion_tokens", 0)
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"t": round(time.time() - t0, 2), "user": user, "response": text,
                                    "error": err, "usage": usage}) + "\n")
        return text


class MockLLM:
    """Offline stand-in: valid JSON with random programs and intents (pipeline tests)."""
    def __init__(self, seed=0, d=6, h=16, k=8):
        self.rng, self.d, self.h, self.k = np.random.default_rng(seed), d, h, k
        self.calls = self.failures = self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, system, user):
        self.calls += 1
        props = []
        for _ in range(self.k):
            prog = nam_dsl.random_program(self.rng, self.d, self.h)
            j = prog[0]["feature"]
            props.append({"parent": 0, "intent": {"target": None, "mechanism": nam_dsl.MECHANISM[prog[0]["op"]],
                                                   "reduce": [j], "increase": [], "rationale": "mock"},
                          "program": prog})
        return "```json\n" + json.dumps({"proposals": props}) + "\n```"


SYSTEM = (
    "You are editing the weights of a trained Neural Additive Model (NAM). Goal: construct its Rashomon set, "
    "i.e. alternative models whose loss on the same data stays within +{cap:.0f}% of the original, and in "
    "particular find such models that BREAK the original model's conclusions (feature-importance orders, top "
    "feature, monotone directions). You do this by writing short edit programs in a fixed command language. "
    "After each edit, the edited features are frozen and every other feature's output weights and the bias are "
    "refit by least squares (repair); a candidate is kept only if its loss is within the cap. Prefer edits whose "
    "measured effect matches your declared intent, and the shortest program that achieves it. "
    "Reply with a single JSON object and nothing else."
)


def _fmt_shares(v, names):
    return ", ".join(f"[{j}] {names[j]}: {v[j]:.3f}" for j in range(len(v)))


def build_prompt(ctx, archive, shares, k, names, max_feedback=12, max_archive=6):
    I0 = nam.importance(ctx.f0, ctx.Xs, ctx.act)
    s0 = nam.direction(ctx.f0, ctx.Xs, ctx.act)
    found = {}
    for _, rec in ctx.live:
        for key in rec["effect"]["flips"]:
            found[key] = min(found.get(key, 9), rec["effect"]["eps"])
    concl_lines = []
    for c in ctx.concl:
        key = nam.key(c)
        status = f"BROKEN (best loss +{100 * found[key]:.2f}%)" if key in found else "unbroken"
        concl_lines.append(f"- {key}: {status}")
    acts = [", ".join(f"{nam.ACTS[m]}x{int((ctx.f0['A'][j] == m).sum())}" for m in range(len(nam.ACTS))
                      if (ctx.f0["A"][j] == m).any()) for j in range(ctx.d)]
    ops = "\n".join(f"- {op}: " + ", ".join(
        f"{a}=" + (f"int feature index 0..{ctx.d - 1}" if s[0] == "feature" else
                   f"int unit index 0..{ctx.h - 1}" if s[0] == "unit" else
                   f"one of {s[1]}" if s[0] == "choice" else f"float in [{s[1]}, {s[2]}]")
        for a, s in spec.items()) for op, spec in nam_dsl.OPS.items())
    # archive: f0 plus most different members by importance share
    idx = [0]
    if len(archive) > 1:
        V = np.array(shares)
        dist = np.abs(V - V[0]).sum(1)
        idx += [int(i) for i in np.argsort(-dist)[:max_archive - 1] if i != 0]
    arch_lines = []
    for i in idx:
        e = 0.0 if i == 0 else ctx.eps_of(archive[i])
        arch_lines.append(f"- parent {i}: loss +{100 * e:.2f}%, shares {np.round(shares[i], 3).tolist()}")
    fb = []
    for _, rec in ctx.live[-max_feedback:]:
        eff = rec["effect"]
        fb.append(json.dumps({"program": rec["program"], "intent": rec.get("intent"),
                              "loss_change_pct": round(100 * eff["eps"], 2),
                              "importance_share_delta": eff["importance_delta"],
                              "flipped": eff["flips"], "repair_share": round(eff["repair_share"], 2),
                              "intent_match": rec.get("intent_match")}))
    for rj in ctx.live_rejects[-6:]:
        fb.append(json.dumps({"program": rj["program"], "rejected": rj["reason"]}))
    R = np.corrcoef(ctx.Xs.T)
    corr = "; ".join(f"[{i}]-[{j}] {R[i, j]:+.2f}" for i in range(ctx.d) for j in range(i + 1, ctx.d) if abs(R[i, j]) >= 0.3)
    user = f"""Features (index, name): {', '.join(f'[{j}] {n}' for j, n in enumerate(names))}
Feature correlations on the data (|r| >= 0.3): {corr or 'none'}
Architecture: each feature j has its own subnetwork g_j(x_j) = sum_u V[j,u] * act_u(W[j,u] * x_j + C[j,u]) with {ctx.h} hidden units; prediction = sum_j g_j(x_j) + b.
Reference activations per feature: {acts}
Reference importance shares (variance of g_j, normalized): {_fmt_shares(I0 / I0.sum(), names)}
Reference monotone directions (sign of cov(g_j, x_j)): {np.sign(s0).astype(int).tolist()}
Loss cap: +{100 * ctx.cfg['eps_search']:.0f}% over the reference.

Conclusions of the reference model (break the unbroken ones; lower loss increase is better):
{chr(10).join(concl_lines)}
Key format: top1:j = feature j has the largest importance; order:a>b = importance(a) >= importance(b); sign:j+ / sign:j- = monotone direction of feature j.

Command language (a program is a list of 1..{nam_dsl.MAX_LEN} commands; feature and unit indices are integers).
Each command is a JSON object whose key "op" names the command, e.g. {{"op": "flatten", "feature": 1}} or {{"op": "scale_shape", "feature": 2, "factor": 0.5}}. Any other key name or extra key makes the program invalid.
{ops}

Archive members you may edit (choose "parent"):
{chr(10).join(arch_lines)}

Recent measured outcomes (most recent last):
{chr(10).join(fb) if fb else '(none yet)'}

Propose exactly {k} edit programs. Return JSON:
{{"proposals": [{{"parent": <int>, "intent": {{"target": "<conclusion key>", "mechanism": "<one of {VOCAB}>", "reduce": [<feature indices whose importance should fall>], "increase": [<feature indices whose importance should rise>], "rationale": "<one sentence>"}}, "program": [<commands>]}}]}}"""
    return SYSTEM.format(cap=100 * ctx.cfg["eps_search"]), user


def parse(text, n_archive):
    if not text:
        return []
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for p in obj.get("proposals", []) if isinstance(obj, dict) else []:
        if not isinstance(p, dict):
            continue
        parent = p.get("parent", 0)
        if not isinstance(parent, int) or not 0 <= parent < n_archive:
            parent = 0
        intent = p.get("intent") if isinstance(p.get("intent"), dict) else {}
        intent = {"target": intent.get("target"), "mechanism": intent.get("mechanism"),
                  "reduce": [j for j in intent.get("reduce", []) if isinstance(j, int)] if isinstance(intent.get("reduce"), list) else [],
                  "increase": [j for j in intent.get("increase", []) if isinstance(j, int)] if isinstance(intent.get("increase"), list) else [],
                  "rationale": str(intent.get("rationale", ""))[:300]}
        out.append((parent, p.get("program"), intent))
    return out


def make_proposer(ctx, client, names, k):
    state = {"empty": 0}

    def propose(archive, shares):
        system, user = build_prompt(ctx, archive, shares, k, names)
        items = parse(client(system, user), len(archive))
        if not items:
            state["empty"] += 1
            ctx.live_rejects.append({"program": None, "reason": "unparseable or empty response"})
            if state["empty"] >= 5:
                raise RuntimeError("LLM returned no usable proposals 5 times in a row")
        else:
            state["empty"] = 0
        return items
    return propose


class ReplayLLM:
    """Replays logged responses in order (no API). Reproduces a logged run exactly
    because the edit seeds come from the job's seeded rng."""
    def __init__(self, path):
        self.items = [json.loads(l) for l in open(path)]
        self.i = 0
        self.calls = self.failures = self.prompt_tokens = self.completion_tokens = 0

    def __call__(self, system, user):
        if self.i >= len(self.items):
            raise RuntimeError("replay log exhausted")
        it = self.items[self.i]
        self.i += 1
        self.calls += 1
        u = it.get("usage") or {}
        self.prompt_tokens += u.get("prompt_tokens", 0)
        self.completion_tokens += u.get("completion_tokens", 0)
        return it["response"]
