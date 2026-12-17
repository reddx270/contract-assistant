"""
contract_engine.py -- general-purpose offline contract advisory (M9 capstone).
No clause numbers, topics or test answers are written into this file or its prompts.
Everything contract-specific comes from the ingested document and the workspace config.

  uv run contract_engine.py ingest samples/Sample_Contract_GCC_SCC.docx --ws sample_tower --precedence SCC,GCC
  uv run contract_engine.py claim  samples/letters/Claim-14.txt --ws sample_tower
  uv run contract_engine.py ask    "What is the DLP?" --ws sample_tower
  uv run contract_engine.py score  golden_claims.json            (compare the advice files with my own verdicts)
Optional per contract: workspaces/<ws>/standing_clauses.txt -- clause ids (one per line) that bear on most claims,
such as site-inspection or no-compensation clauses. They are supplied for every claim. You choose them; the code doesn't.
  add --mock to test the plumbing without an LLM; --model qwen2.5:7b is the default (Ollama).
  DEMO (online): --api anthropic [--model claude-haiku-5-5]   needs ANTHROPIC_API_KEY; claims assessed in parallel.
                 --api openai --base-url <endpoint> --model <m> any OpenAI-compatible API (OPENAI_API_KEY).
  Online mode sends the clauses and the letter to the provider. Use it only with documents cleared for that.

Document format: each clause starts with a typed heading  'GCC 8.1 [Title]'  (any PART label).
Needs rag_core.py and glossary.py in the same folder.
"""
import argparse, hashlib, json, os, re, sys, time
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from glossary import SITE_ABBR, expand
from rag_core import bm25

HEAD = re.compile(r"^([A-Z]{2,6})\s+(\d+(?:\.\d+){0,2})\s*\[([^\]]+)\]\s*:?\s*(.*)$")
SKIP = re.compile(r"^(Section\s+\d+\s*:|Part\s+[A-Z]\s*:|Related .*\(proposed)", re.I)
MAX_CHARS, K_PER_TIER, DENSE_FLOOR = 900, 3, 0.30      # DENSE_FLOOR is NOT yet calibrated on a golden set
K_XREF = 2                                              # extra chunks: clauses the retrieved text refers to
K_EXTRA = 1                                             # per tier, per extra query (summary, exclusions)
# Generic contract language for exclusions. Not tied to any contract or clause: most contracts put risk on the
# contractor with words like these, and the clauses that decide a claim are often written this way.
EXCLUSION_QUERY = ("contractor shall not be entitled to any compensation, extra payment or claim; at his own cost; "
                   "deemed to be included in the rates; no extra rate will be considered")
POSITIONS = ["ADMISSIBLE", "PARTLY ADMISSIBLE", "NOT ADMISSIBLE", "NEEDS FACTS", "NOT COVERED"]
AMOUNTS = ["NOT APPLICABLE", "TO BE VALUED", "FIXED BY CONTRACT", "REJECTED"]
ROLES = ["AGAINST THE CONTRACTOR'S CLAIM", "IN FAVOUR OF THE CONTRACTOR'S CLAIM", "DOES NOT APPLY TO THIS CLAIM"]
XREF = re.compile(r"\b(?:Sub-)?(?:Clauses?|Paras?)\s*(?:Nos?\.?\s*)?(\d+(?:\.\d+){0,2}(?:\s*(?:,|&|and|to)\s*\d+(?:\.\d+){0,2})*)", re.I)
STOP = set("shall will that this with from have been were which their there under such also into than them they would "
           "should could being other where when what your about only each more most some very does".split())
clean = lambda t: re.sub(r"\s{2,}", " ", re.sub(r"#+\s*|\((?:[A-Z]{2,6},\s*)?part \d+ of \d+\)", "", str(t or ""))).strip()
norm = lambda s: re.sub(r"[^a-z0-9%.]+", " ", (s or "").lower()).strip()
NUM = re.compile(r"\d+(?:\.\d+)?%?")
WORDS = {"seven": 7, "ten": 10, "fourteen": 14, "fifteen": 15, "twenty one": 21, "twenty eight": 28, "thirty": 30}

# ---------------------------------------------------------------- ingest + chunk
def read_paragraphs(path: Path):
    if path.suffix.lower() == ".docx":
        import docx
        return [p.text.strip() for p in docx.Document(str(path)).paragraphs if p.text.strip()]
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

def parse_clauses(paras):
    rows = []
    for p in paras:
        m = HEAD.match(p)
        if m:
            rows.append({"tier": m[1], "clause": f"{m[1]} {m[2]}", "title": m[3].strip(), "body": [m[4]] if m[4] else []})
        elif rows and not SKIP.match(p):
            rows[-1]["body"].append(p)
    df = pd.DataFrame(rows)
    df["body"] = df.body.map("\n".join)
    return df

def split_body(body, max_chars=MAX_CHARS):
    """Pack whole sentences up to max_chars. A sentence longer than max_chars is split on words."""
    sents = [s for s in re.split(r"(?<=[.;:])\s+|\n", body) if s.strip()]
    pieces = []
    for s in sents:
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars); cut = cut if cut > 0 else max_chars
            pieces.append(s[:cut]); s = s[cut:].strip()
        pieces.append(s)
    out, cur = [], ""
    for s in pieces:
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur); cur = s
        else:
            cur = f"{cur} {s}".strip()
    return out + ([cur] if cur else [])

def make_chunks(clauses):
    rows = []
    for c in clauses.itertuples():
        parts = split_body(c.body) or [""]
        for i, t in enumerate(parts, 1):
            rows.append({"tier": c.tier, "clause": c.clause, "title": c.title, "part": i, "of": len(parts),
                         "text": f"{c.clause} [{c.title}]\n{t}"})          # header repeated; no precedence wording
    return pd.DataFrame(rows)

# ---------------------------------------------------------------- workspace
class Workspace:
    def __init__(self, name, root="workspaces", dense=True):
        self.dir = Path(root) / re.sub(r"[^a-zA-Z0-9_-]", "_", name.lower()); self.dense = dense

    def ingest(self, source, precedence):
        self.dir.mkdir(parents=True, exist_ok=True)
        clauses = parse_clauses(read_paragraphs(Path(source)))
        tiers = list(dict.fromkeys(clauses.tier))
        prec = precedence or tiers
        if set(prec) != set(tiers): sys.exit(f"--precedence {prec} does not match document parts {tiers}")
        clauses.to_csv(self.dir / "clauses.csv", index=False)
        (self.dir / "config.json").write_text(json.dumps({"source": str(source), "precedence": prec}))
        ch = make_chunks(clauses)
        print(f"{self.dir}: {len(clauses)} clauses {clauses.tier.value_counts().to_dict()} -> {len(ch)} chunks, "
              f"longest {ch.text.str.len().max()} chars | precedence (highest first): {prec}")
        empty = clauses.clause[clauses.body.str.len() < 10].tolist()
        if empty: print("near-empty clauses (kept):", empty)

    def load(self):
        self.clauses = pd.read_csv(self.dir / "clauses.csv", dtype=str).fillna("")
        self.cfg = json.loads((self.dir / "config.json").read_text())
        self.prec = self.cfg["precedence"]
        self.chunks = make_chunks(self.clauses)
        self.full = {c.clause: f"{c.title}\n{c.body}" for c in self.clauses.itertuples()}
        self.model = self.E = None
        f = self.dir / "standing_clauses.txt"                             # one clause id per line, '#' for comments
        self.standing = [canon_id(self, l.split("#")[0], list(self.clauses.clause)) for l in f.read_text().splitlines()
                         if l.split("#")[0].strip()] if f.exists() else []
        bad = [x for x in self.standing if x not in set(self.clauses.clause)]
        if bad: sys.exit(f"standing_clauses.txt: not in this contract: {bad}")
        if self.dense:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("all-mpnet-base-v2")
                key = hashlib.sha1("\x1f".join(self.chunks.text).encode()).hexdigest()[:16]
                cache = self.dir / f"emb_{key}.npy"                       # persistence: encode once per document
                if cache.exists(): self.E = np.load(cache)
                else:
                    self.E = self.model.encode(list(self.chunks.text), normalize_embeddings=True); np.save(cache, self.E)
            except ImportError:
                print("!! sentence-transformers missing -> keyword search only")
        return self

    def _fused(self, query):
        q = expand(query, abbr=SITE_ABBR)
        S = bm25(self.chunks.text, [q])[0]
        rank = lambda v: (-v).argsort().argsort() + 1
        fused = np.where(S > 0, 1 / (60 + rank(S)), 0.0); cos_max = 0.0
        if self.E is not None:
            cos = self.E @ self.model.encode([q], normalize_embeddings=True)[0]
            cos_max = float(cos.max()); fused = fused + 1 / (60 + rank(cos))
        return fused, S.max() > 0 or cos_max >= DENSE_FLOOR

    def search_union(self, main, extras, k=K_PER_TIER, k_extra=K_EXTRA):
        """Main query keeps its top-k per tier; each extra query ADDS its best k_extra per tier.
        Union, not a summed score, so an extra query can never push out what the main query found."""
        picked = list(self.search(main, k))
        tier, clause = self.chunks.tier.to_numpy(), self.chunks.clause.to_numpy()
        for q in extras:
            f, ok = self._fused(q)
            if not ok: continue
            for t in self.prec:
                have = set(clause[picked])
                idx = [int(i) for i in np.flatnonzero(tier == t)[np.argsort(-f[tier == t])] if clause[i] not in have]
                picked += [i for i in idx[:k_extra] if f[i] > 0]
        return sorted(set(picked), key=lambda j: (-self.prec.index(tier[j]), j))

    def add_standing(self, picked, query):
        """Best-matching part of each standing clause that the search did not already supply."""
        clause = self.chunks.clause.to_numpy(); have = set(clause[picked]); f, _ = self._fused(query)
        for cid in self.standing:
            cand = np.flatnonzero(clause == cid)
            if len(cand) and cid not in have: picked.append(int(cand[np.argmax(f[cand])]))
        tier = self.chunks.tier.to_numpy()
        return sorted(set(picked), key=lambda j: (-self.prec.index(tier[j]), j))

    def search(self, queries, k=K_PER_TIER):
        """Stemmed BM25 + mpnet (RRF). Top-k PER TIER, then clauses the retrieved text refers to ('Clause 9 hereof')."""
        queries = [queries] if isinstance(queries, str) else [q for q in queries if q.strip()]
        parts = [self._fused(q) for q in queries]
        if not any(ok for _, ok in parts): return []                      # no evidence -> say so
        fused = sum(f for f, _ in parts)
        tier, clause = self.chunks.tier.to_numpy(), self.chunks.clause.to_numpy()
        picked = []
        for t in reversed(self.prec):                                     # lowest priority first, highest last
            idx = np.flatnonzero(tier == t); idx = idx[np.argsort(-fused[idx])][:k]
            picked += [int(i) for i in idx if fused[i] > 0]
        extra = []
        for i in picked:                                                  # one hop along cross-references
            for m in XREF.finditer(self.chunks.text[i]):
                for n in re.findall(r"\d+(?:\.\d+){0,2}", m[1]):
                    exact = np.flatnonzero(clause == f"{tier[i]} {n}")
                    cand = exact if len(exact) else np.flatnonzero(np.char.startswith(clause.astype(str), f"{tier[i]} {n}."))
                    extra += [int(j) for j in cand if j not in picked]
        extra = sorted(set(extra), key=lambda j: -fused[j])[:K_XREF]
        return sorted(set(picked + extra), key=lambda j: (-self.prec.index(tier[j]), j))

    def context(self, idx):
        c = self.chunks.iloc[idx]
        blocks = [f"[{r.clause}] {r.title} (part {r.part} of {r.of})\n{r.text.split(chr(10), 1)[1]}"
                  for r in c.itertuples()]
        return list(dict.fromkeys(c.clause)), "\n\n".join(blocks)

    def precedence_rule(self):
        if len(self.prec) < 2: return ""
        return (f"Order of precedence (set by the user for this contract): {' prevails over '.join(self.prec)} "
                f"where they conflict; a lower document applies where the higher one is silent.")

# ---------------------------------------------------------------- LLM
EXTRACT_SCHEMA = {"type": "object", "required": ["letter_ref", "letter_date", "from_party", "claims"], "properties": {
    "letter_ref": {"type": "string"}, "letter_date": {"type": "string"}, "from_party": {"type": "string"},
    "claims": {"type": "array", "items": {"type": "object",
        "required": ["head", "summary", "event_date", "amount", "search_query"], "properties": {
            "head": {"type": "string"}, "summary": {"type": "string"}, "event_date": {"type": "string"},
            "amount": {"type": "string"}, "search_query": {"type": "string"}}}}}}
ASSESS_SCHEMA = {"type": "object",
    "required": ["position", "amount_position", "reasoning", "citations", "notice_period_days", "limit_percent",
                 "ask_contractor", "check_internally"],
    "properties": {"position": {"type": "string", "enum": POSITIONS},
        "amount_position": {"type": "string", "enum": AMOUNTS}, "reasoning": {"type": "string", "maxLength": 900},
        "citations": {"type": "array", "items": {"type": "object", "required": ["clause", "key_phrase", "role"],
                      "properties": {"clause": {"type": "string"}, "key_phrase": {"type": "string", "maxLength": 80},
                                     "role": {"type": "string", "enum": ROLES}}}},
        "notice_period_days": {"type": "integer"}, "limit_percent": {"type": "number"},
        "ask_contractor": {"type": "array", "items": {"type": "string"}},
        "check_internally": {"type": "array", "items": {"type": "string"}}}}
ANSWER_SCHEMA = {"type": "object", "required": ["covered", "answer", "citations"], "properties": {
    "covered": {"type": "boolean"}, "answer": {"type": "string"}, "citations": ASSESS_SCHEMA["properties"]["citations"]}}

EXTRACT_PROMPT = """Read the contractor's letter. Return its reference, its date, the sender, and every separate claim or request.
A claim is one event or cause the contractor relies on. Cost items, a table of expenses or a breakdown of one event
belong to ONE claim, with the total as its amount. A total line is never a claim of its own.
For each claim: head (short title), summary (one sentence, the contractor's case), event_date (date of the event or
instruction exactly as written, else ""), amount (as written, else ""), search_query (5 to 10 plain words naming the contract topics that
govern this claim). Do not judge the claims. Do not add anything that is not in the letter."""

def assess_prompt(ws):
    return f"""You help a Project Manager assess ONE claim from a contractor, using ONLY the contract clauses supplied.
The contractor may be right, partly right or wrong. Decide from the clauses, not from habit.
{ws.precedence_rule()}
position (entitlement only): {' | '.join(POSITIONS)}. NEEDS FACTS = the clauses decide it only once a fact is checked.
NOT COVERED = no supplied clause governs it.
amount_position (the money, decided separately): {' | '.join(AMOUNTS)}. Entitlement never accepts the amount claimed.
Use TO BE VALUED unless a quoted clause fixes the amount or rate; REJECTED when there is no entitlement;
NOT APPLICABLE when no money is claimed.
citations: cite EVERY clause you rely on, including the one that governs valuation. Give the clause id exactly as shown
in square brackets, and key_phrase: ONLY THE FIRST 8 WORDS of the sentence you rely on, copied exactly. The full
sentence is looked up for you, so never copy more than 8 words. role: whether the clause works against the contractor's claim, in its favour, or does not apply to it. When a higher-priority clause on the same subject is supplied, cite it.
Every number you state must appear in a cited sentence or in the claim.
notice_period_days: if a quoted clause sets a period within which the contractor must notify this kind of claim, give
the days and cite that sentence; otherwise 0.
limit_percent: if a cited sentence sets a percentage limit that the claim's percentage must be compared with, give it; otherwise 0.
ask_contractor: at most 3 records or documents only the contractor can supply (written as requests).
check_internally: at most 3 things the Project Manager checks from our own records, rates or the contract.
reasoning: at most 2 sentences, 50 words in total. Refer to clauses by id only, such as "GCC 5.18". No new numbers.
Never state as fact something you listed in ask_contractor or check_internally."""

class Ollama:
    parallel = False                                                      # one CPU: claims run one after another
    def __init__(self, model): self.model, self.last, self.raw, self.label = model, "", "", f"ollama:{model}"
    def json(self, system, user, schema):
        import ollama
        r = ollama.chat(model=self.model, format=schema, keep_alive="15m",
                        options={"temperature": 0, "seed": 0, "num_ctx": 8192},
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        self.raw = r["message"]["content"]                               # exactly what the model wrote
        g = lambda k: r.get(k) or 0                                       # durations are in nanoseconds
        self.last = (f"load {g('load_duration') / 1e9:.0f}s | read {g('prompt_eval_count')} tok in {g('prompt_eval_duration') / 1e9:.0f}s"
                     f" | wrote {g('eval_count')} tok in {g('eval_duration') / 1e9:.0f}s"
                     f" ({g('eval_count') / max(g('eval_duration') / 1e9, 1e-9):.1f} tok/s)")
        try: return json.loads(r["message"]["content"])
        except json.JSONDecodeError: return {}

API_DEFAULT = {"anthropic": "claude-sonnet-5-5", "openai": ""}            # openai-compatible: name the model with --model

class CloudLLM:
    """Demo backend: same .json(system, user, schema) contract as Ollama, over an API.
    ONLINE -- the clauses and the letter leave this machine. Use only with documents cleared for that.
    provider 'anthropic': key in ANTHROPIC_API_KEY. The schema is enforced by forcing a single tool call.
    provider 'openai'   : any OpenAI-compatible endpoint (OpenAI, Groq, OpenRouter...): OPENAI_API_KEY, base_url.
    Thread-safe: several claims are assessed at once, so timings are kept per thread."""
    parallel = True
    def __init__(self, provider, model, api_key=None, base_url=None):
        import threading
        self.provider, self.model, self._tl = provider, model, threading.local()
        self.vendor = "gemini" if "generativelanguage.googleapis" in (base_url or "") else provider   # for labels only
        if provider == "anthropic":
            import anthropic
            self.client = anthropic.Anthropic(api_key=api_key or None, max_retries=3, timeout=120)
        else:
            import openai
            self.client = openai.OpenAI(api_key=api_key or None, base_url=base_url or None, max_retries=3, timeout=120)
    last = property(lambda s: getattr(s._tl, "last", "")); raw = property(lambda s: getattr(s._tl, "raw", ""))
    label = property(lambda s: f"{s.vendor}:{s.model}")

    def json(self, system, user, schema):
        t = time.perf_counter()
        if self.provider == "anthropic":
            r = self.client.messages.create(
                model=self.model, max_tokens=4096, temperature=0, system=system,
                messages=[{"role": "user", "content": user}],
                tools=[{"name": "record", "description": "Record the result.", "input_schema": schema}],
                tool_choice={"type": "tool", "name": "record"})
            out = next((b.input for b in r.content if b.type == "tool_use"), {})
            tin, tout = r.usage.input_tokens, r.usage.output_tokens
            self._tl.raw = json.dumps(out)
        else:
            import openai
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            plain = [{**msgs[0], "content": system + "\nReply with one JSON object matching this schema:\n" + json.dumps(schema)}, msgs[1]]
            tries = [(msgs, {"type": "json_schema", "json_schema": {"name": "record", "schema": schema}}),   # strict schema
                     (plain, {"type": "json_object"}),                                                     # JSON mode
                     (plain, None)]                                                                        # prompt only
            errors = []
            for m, fmt in tries[getattr(self, "_mode", 0):]:              # remember what worked: no retries on every call
                try:
                    kw = {"response_format": fmt} if fmt else {}
                    r = self.client.chat.completions.create(model=self.model, temperature=0, messages=m, **kw)
                    self._mode = tries.index((m, fmt)); break
                except (openai.BadRequestError, openai.NotFoundError, openai.UnprocessableEntityError) as e:
                    if isinstance(e, openai.NotFoundError) and not errors: raise   # wrong model or URL: say so at once
                    errors.append(f"{(fmt or {}).get('type', 'prompt-only')}: {e}")
            else:
                raise RuntimeError("API refused every output mode:\n  " + "\n  ".join(errors))
            self._tl.raw = r.choices[0].message.content or ""
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", self._tl.raw.strip())   # prompt-only replies may be fenced
            try: out = json.loads(txt)
            except json.JSONDecodeError: out = {}
            tin, tout = (r.usage.prompt_tokens, r.usage.completion_tokens) if r.usage else (0, 0)
        self._tl.last = f"{self.label} | read {tin} tok, wrote {tout} tok in {time.perf_counter() - t:.1f}s"
        return out if isinstance(out, dict) else {}

class MockLLM:
    """Plumbing test only: splits numbered items, quotes the first sentence of the first clause. No judgement."""
    parallel, label = False, "mock"
    def json(self, system, user, schema):
        if "claims" in schema["properties"]:
            ref = re.search(r"Ref:\s*([^|\n]+)", user); dt = re.search(r"Date:\s*([^\n|]+)", user)
            items = re.findall(r"(?m)^(\d+)\.\s+([^:\n]+):\s*(.+)$", user)
            return {"letter_ref": ref[1].strip() if ref else "", "letter_date": dt[1].strip() if dt else "",
                    "from_party": "", "claims": [{"head": h.strip(), "summary": b.strip(), "amount": "",
                    "event_date": (re.search(r"\d{2}-[A-Za-z]{3}-\d{4}", b) or [""])[0],
                    "search_query": h.strip()} for _, h, b in items]}
        m = re.search(r"\[(\S+ [\d.]+)\] [^\n]*\n([^\n]+)", user)
        cites = [{"clause": m[1], "key_phrase": " ".join(m[2].split()[:8]), "role": ROLES[0]}] if m else []
        if "covered" in schema["properties"]: return {"covered": bool(m), "answer": "(mock)", "citations": cites}
        return {"position": "NEEDS FACTS", "amount_position": "TO BE VALUED", "reasoning": "(mock)", "citations": cites, "notice_period_days": 0,
                "limit_percent": 0, "ask_contractor": [], "check_internally": []}

# ---------------------------------------------------------------- checks (Python, no LLM)
def canon_id(ws, cid, ctx_ids):
    """'### GCC 6.13 [Title]', 'gcc6.13', 'Clause 6.13' -> 'GCC 6.13'. A bare number maps only if unambiguous."""
    cid = str(cid or "")
    m = re.search(rf"\b({'|'.join(ws.prec)})\s*(\d+(?:\.\d+){{0,2}})", cid, re.I)
    if m: return f"{m[1].upper()} {m[2]}"
    n = re.search(r"\d+(?:\.\d+){0,2}", cid)
    hits = [i for i in ctx_ids if n and i.split()[1] == n[0]]
    return hits[0] if len(hits) == 1 else cid.strip()

def to_parent(cid, ctx_ids):
    """'GCC 9.1.1' not supplied but 'GCC 9.1' is -> 'GCC 9.1' (the sub-clause is numbered inside its parent's text)."""
    while cid not in ctx_ids and cid.count(".") >= 1 and len(cid.split()) == 2:
        cid = cid.rsplit(".", 1)[0]
    return cid

def find_sentence(text, phrase):
    """The model points with a short phrase; Python returns the whole sentence it sits in."""
    ph = norm(phrase)
    if len(ph.split()) < 3: return ""
    sents = re.split(r"(?<=[.;])\s+|\n", text)
    for probe in (ph, " ".join(ph.split()[:8])):                         # long phrase spanning sentences -> its start
        for sent in sents:
            if probe in norm(sent): return " ".join(sent.split())
    return ""

def check(ws, out, ctx_ids, own_text="", seen=None):
    """Gold-free checks. own_text = the claim/question: numbers taken from it are legitimate.
    seen = {clause: text actually supplied to the model}; a phrase must come from what it was shown."""
    seen = seen or ws.full
    cites, relabelled = [], []
    for c in (out.get("citations") or []):
        cid = canon_id(ws, c.get("clause"), ctx_ids)
        phrase = c.get("key_phrase") or c.get("quote") or ""
        if cid not in set(ws.clauses.clause) and len(cid.split()) == 2:
            same_no = [i for i in ctx_ids if i.split()[1] == cid.split()[1]]
            if len(same_no) == 1:
                relabelled.append(f"{cid} -> {same_no[0]}")
                for k in ("reasoning", "answer"):                         # keep the prose consistent with the citation
                    if k in out: out[k] = re.sub(rf"\b{re.escape(cid)}\b", same_no[0], str(out[k]))
                cid = same_no[0]
        if cid not in ctx_ids and len(cid.split()) == 2:                  # sub-clause printed inside another clause's text
            tier, num = cid.split()
            near = [i for i in ctx_ids if i.startswith(f"{tier} {num.split('.')[0]}.")]
            home = [i for i in near if find_sentence(seen.get(i, ""), phrase)]
            cid = home[0] if home else (to_parent(cid, ctx_ids) if to_parent(cid, ctx_ids) in ctx_ids else cid)
        cites.append({"clause": cid, "key_phrase": phrase, "role": c.get("role", ""),
                      "quote": find_sentence(seen.get(cid, ""), phrase)})
    out["citations"] = cites
    for k in ("reasoning", "answer"):
        if k in out: out[k] = clean(out[k])
    quotes = " ".join(norm(c.get("quote")) for c in cites)
    said = norm(" ".join(str(out.get(k, "")) for k in ("reasoning", "answer")))
    allowed = quotes + " " + norm(own_text)
    flags, repaired = [], []
    if not cites: flags.append("no citation")
    if any(c["clause"] not in ctx_ids for c in cites): flags.append("cites a clause that was not supplied")
    if any(c["clause"] in ctx_ids and not c["quote"] for c in cites):
        flags.append("key phrase not found in the cited clause as supplied")
    ref = re.compile(rf"\b(?:{'|'.join(t.lower() for t in ws.prec)}|clauses?|paras?) \d+(?:\.\d+){{0,2}}")
    loose = sorted({n for n in NUM.findall(ref.sub(" ", said)) if n not in allowed})
    for n in list(loose):                                                 # evidence repair, within cited clauses only
        for c in [c for c in cites if c["clause"] in ctx_ids]:
            sents = [x for x in re.split(r"(?<=[.;])\s+|\n", seen.get(c["clause"], "")) if n in norm(x).split() or
                     (n.endswith("%") and n in norm(x).replace(" %", "%"))]
            if sents:
                cites.append({"clause": c["clause"], "key_phrase": "(added by checker)", "role": c.get("role", ""),
                              "quote": " ".join(sents[0].split())})
                repaired.append(f"{n} found in {c['clause']}"); loose.remove(n); break
    quotes = " ".join(norm(c.get("quote")) for c in cites)
    if loose: flags.append(f"numbers not in a quote or the claim: {loose}")
    tiers = [(c["clause"].split() or [""])[0] for c in cites]
    rank = [ws.prec.index(t) for t in tiers if t in ws.prec]
    higher = [t for t in ws.prec[:min(rank)] if any(i.startswith(t + " ") for i in ctx_ids)] if rank else []
    notes = [f"wrong part label corrected: {relabelled}"] if relabelled else []
    notes += [f"sentence added from the cited clause to support {repaired}"] if repaired else []
    notes += [f"only lower-priority clauses cited; {higher} clauses were supplied, confirm they are silent"] if higher else []
    cited = {c["clause"] for c in cites}                                 # clause ids named in the prose
    named = {f"{t.upper()} {n}" for t, n in re.findall(rf"\b({'|'.join(ws.prec)})\s+(\d+(?:\.\d+){{0,2}})", said, re.I)}
    known = lambda x, pool: any(p == x or p.startswith(x + ".") for p in pool)
    for x in sorted(named):
        if x not in set(ws.clauses.clause) and not known(x, set(ws.clauses.clause)):
            same_no = [i for i in ctx_ids if i.split()[1] == x.split()[1]]
            if len(same_no) == 1:
                for k in ("reasoning", "answer"):
                    if k in out: out[k] = re.sub(rf"\b{re.escape(x)}\b", same_no[0], str(out[k]), flags=re.I)
                named.discard(x); named.add(same_no[0]); notes.append(f"wrong part label corrected in text: {x} -> {same_no[0]}")
    ghost = sorted(x for x in named if not known(x, ctx_ids) and to_parent(x, ctx_ids) not in ctx_ids)
    if ghost: flags.append(f"refers to clauses that were not supplied: {ghost}")
    unq = sorted(x for x in named if known(x, ctx_ids) and not known(x, cited))
    if unq: notes.append(f"named without a quote: {unq}")
    if "not covered" in said and out.get("position") not in (None, "NOT COVERED"):
        notes.append("reasoning says 'not covered': confirm whether a clause bars the claim or the contract is silent")
    if "answer" in out and cites:                                        # short answers: wording must come from the quotes
        words = [w for w in re.findall(r"[a-z]{4,}", norm(out["answer"])) if w not in STOP]
        miss = sorted({w for w in words if w not in allowed})
        if words and len(miss) / len(set(words)) > 0.25: flags.append(f"wording not found in the cited sentences: {miss}")
    roles = {c.get("role") for c in cites}
    if cites and "answer" not in out and not roles <= set(ROLES):
        flags.append("citation role not given by the model")               # can't judge grounds without it
    elif cites and "answer" not in out:
        if out.get("position") == "NOT ADMISSIBLE" and ROLES[0] not in roles:
            flags.append("rejected without a clause against the claim")
        if out.get("position") in ("ADMISSIBLE", "PARTLY ADMISSIBLE") and ROLES[1] not in roles:
            flags.append("admitted without a clause in favour of the claim")
    note = "; ".join(notes)
    return flags, note, quotes

def time_bar(days, quotes, event_date, letter_date):
    """Always reports: a missing notice period is a finding, not silence."""
    first = lambda d: (re.search(r"\d{1,2}[-/ ][A-Za-z0-9]{2,9}[-/ ]\d{2,4}", str(d or "")) or [d])[0]
    e, l = (pd.to_datetime(first(d), dayfirst=True, errors="coerce") for d in (event_date, letter_date))
    gap = None if pd.isna(e) or pd.isna(l) else (l - e).days
    seen = f"letter is {gap} days after the event" if gap is not None else "no event date in the letter"
    if not days: return f"Notice: no notice period quoted from the supplied clauses; {seen}. Not tested."
    stated = str(days) in quotes.split() or any(w in quotes and v == days for w, v in WORDS.items())
    if not stated: return f"Notice: {days} days stated by the model but NOT found in a quote; {seen}. Not tested."
    if gap is None: return f"Notice: {days} days (quoted); event date needed to test it."
    return f"Notice: {days} days (quoted); {seen} -> {'WITHIN' if gap <= days else 'LATE'}"

def percent_check(limit, claim_text, quotes, said):
    """Percentages are read from the claim by Python, not by the model. Returns (line, flag)."""
    claimed = sorted({float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", claim_text)})
    if not claimed: return "", ""
    in_quotes = sorted({float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", quotes)})
    if not limit or limit not in in_quotes:
        return (f"Percentage: claim states {claimed}%; no limit confirmed in a cited sentence "
                f"(percentages cited: {in_quotes or 'none'}). Not tested."), ""
    parts = [f"{c:g}% is {'over' if c > limit else 'within'} the {limit:g}% limit by {abs(c - limit):.1f} points" for c in claimed]
    over = any(c > limit for c in claimed)
    flag = "says a limit is exceeded, but every percentage in the claim is within it" if not over and re.search(r"exceed", said, re.I) else ""
    return "Percentage: " + "; ".join(parts), flag

# ---------------------------------------------------------------- tasks
def run_claim(ws, llm, letter_path, limit=0, wide=False, standing=True, say=print):
    letter = Path(letter_path).read_text(encoding="utf-8")
    t_start = time.perf_counter()
    ex = llm.json(EXTRACT_PROMPT, letter, EXTRACT_SCHEMA)
    say(f"  letter read: {len(ex.get('claims', []))} claims | {time.perf_counter() - t_start:.1f}s | {getattr(llm, 'last', '')}")
    for k in ("letter_ref", "letter_date"):                              # keep only what is really in the letter
        if ex.get(k) and norm(ex[k]) not in norm(letter): ex[k] = ""
    claims = ex.get("claims", [])[:limit or None]
    text = lambda c: f"{c['head']}. {c['summary']} Amount: {c.get('amount', '')}. Event date: {c.get('event_date', '')}."
    rows, system = [], assess_prompt(ws)
    jobs = []                                                             # 1. retrieval: local and fast, one at a time
    for n, c in enumerate(claims, 1):
        idx = ws.search_union(f"{c['head']} {c.get('search_query', '')}",
                              [c.get("summary", ""), EXCLUSION_QUERY] if wide else [])
        if standing and idx: idx = ws.add_standing(list(idx), f"{c['head']} {c.get('summary', '')}")
        ids, ctx = ws.context(idx) if idx else ([], "")
        seen = ws.chunks.iloc[idx].groupby("clause").text.apply("\n".join).to_dict() if idx else {}
        jobs.append((n, c, text(c), idx, ids, ctx, seen))

    def assess(job):                                                      # 2. the model call: the slow part
        n, c, claim_text, idx, ids, ctx, seen = job
        t0 = time.perf_counter()
        out = llm.json(system, f"CLAUSES:\n{ctx}\n\nCLAIM:\n{claim_text}", ASSESS_SCHEMA) if idx else \
              {"position": "NOT COVERED", "amount_position": "REJECTED", "reasoning": "No clause retrieved.", "citations": []}
        return out, round(time.perf_counter() - t0, 1), getattr(llm, "last", ""), getattr(llm, "raw", "")

    if getattr(llm, "parallel", False) and len(jobs) > 1:                 # API: all claims at once
        from concurrent.futures import ThreadPoolExecutor
        say(f"  assessing {len(jobs)} claims in parallel ({getattr(llm, 'label', '')})")
        with ThreadPoolExecutor(max_workers=min(len(jobs), 6)) as pool:
            results = list(pool.map(assess, jobs))
    else:
        results = map(assess, jobs)                                       # local: lazily, so progress shows per claim

    for (n, c, claim_text, idx, ids, ctx, seen), (out, secs, last, raw) in zip(jobs, results):   # 3. checks, in order
        flags, note, quotes = check(ws, out, ids, claim_text + " " + letter, seen)
        if out.get("position") == "NOT COVERED": flags = [f for f in flags if f != "no citation"]
        if c.get("amount"):                                               # the money label is settled by rule, not by the model
            if out.get("position") in POSITIONS[:2] and out.get("amount_position") != "FIXED BY CONTRACT":
                out["amount_position"] = "TO BE VALUED"
            elif out.get("position") in ("NOT ADMISSIBLE", "NOT COVERED"):
                out["amount_position"] = "REJECTED"
        pct, pflag = percent_check(out.get("limit_percent"), f"{c['head']} {c['summary']}", quotes,
                                   out.get("reasoning", ""))
        out["reply_paragraph"] = reply_text(out)
        if pflag: flags.append(pflag)
        rows.append({"n": n, **c, "supplied": ids, **out, "flags": flags, "note": note,
                     "time_bar": time_bar(out.get("notice_period_days"), quotes, c.get("event_date"), ex.get("letter_date")),
                     "percent": pct, "seconds": secs, "llm": last, "raw_output": raw})
        say(f"  claim {n}: {out.get('position')} / amount {out.get('amount_position')} | "
              f"{'VERIFIED' if not flags else 'REVIEW: ' + '; '.join(flags)} | {len(idx)} chunks, {len(ctx)} chars | {secs}s\n           {last}")
    ex["seconds_total"] = round(time.perf_counter() - t_start, 1)
    ex["engine"] = getattr(llm, "label", "")
    par = getattr(llm, "parallel", False) and len(rows) > 1
    say(f"  total after startup: {ex['seconds_total']}s " + (f"(claims ran in parallel; slowest {max(r['seconds'] for r in rows):.0f}s)" if par
        else f"(claims {sum(r['seconds'] for r in rows):.0f}s; the rest is reading the letter)"))
    return ex, rows

ENTITLE = {"ADMISSIBLE": "is admissible in principle", "PARTLY ADMISSIBLE": "is admissible in part",
           "NOT ADMISSIBLE": "is not admissible", "NEEDS FACTS": "cannot be determined until the information requested below is provided",
           "NOT COVERED": "is not provided for in the Contract"}
MONEY = {"TO BE VALUED": "The amount claimed is not accepted at this stage and will be valued in accordance with the Contract.",
         "FIXED BY CONTRACT": "The amount will be determined at the rate fixed by the Contract.",
         "REJECTED": "The amount claimed is accordingly not payable.", "NOT APPLICABLE": ""}

def reply_text(out):
    """The reply is assembled from checked fields only: position, amount, cited clause ids, facts needed."""
    ids = list(dict.fromkeys(c["clause"] for c in out.get("citations") or []
                             if c.get("quote") and c.get("role") != ROLES[2]))
    basis = f"Under {', '.join(ids[:-1]) + ' and ' + ids[-1] if len(ids) > 1 else ids[0]}, the" if ids else "The"
    none = re.compile(r"^\s*(no|none|nil|not required|n/?a)\b", re.I)            # "No documents needed" is not a request
    lead = re.compile(r"^\s*(please\s+)?(provide|submit|furnish|send|share)\s+(us\s+)?(with\s+)?", re.I)
    facts = [lead.sub("", f).strip() for f in (out.get("ask_contractor") or []) if not none.match(f)]
    facts = [f[:1].upper() + f[1:] for f in facts if f]
    ask = " Please provide: " + "; ".join(f.rstrip(". ") for f in facts[:3]) + "." if facts else ""
    return f"{basis} claim {ENTITLE.get(out.get('position'), 'is under review')}. {MONEY.get(out.get('amount_position'), '')}{ask}".replace("  ", " ").strip()

def draft_reply(ex, rows):
    """Plain-text draft reply built only from checked fields. Claims that need review are marked."""
    L = [f"Ref: [our reference]    Date: {date.today():%d-%b-%Y}", f"To: {ex.get('from_party') or '[Contractor]'}",
         f"Sub: Your letter {ex.get('letter_ref', '')} dated {ex.get('letter_date', '')}", "", "Dear Sir,", ""]
    for r in rows:
        tag = "" if not r["flags"] else "  [REVIEW REQUIRED before issue]"
        L += [f"{r['n']}. {r['head']}: {r.get('reply_paragraph', '')}{tag}", ""]
    return "\n".join(L + ["Project Manager"])

def report(ws, ex, rows, letter_path):
    L = [f"# Claim advice: {ex.get('letter_ref') or Path(letter_path).name}", "",
         f"DRAFT for review by the contracts team. Contract: {ws.cfg['source']}. Precedence: {' > '.join(ws.prec)}."
         + (f" Engine: {ex['engine']}." if ex.get("engine") else ""), ""]
    for r in rows:
        L += [f"## {r['n']}. {r['head']}", f"- Entitlement: **{r.get('position')}**",
              f"- Amount: **{r.get('amount_position')}**" + (f" (claimed {r['amount']})" if r.get("amount") else ""),
              f"- Check: {'VERIFIED' if not r['flags'] else 'REVIEW REQUIRED: ' + '; '.join(r['flags'])}",
              f"- Reasoning: {r.get('reasoning', '')}"]
        L += [f"- {c['clause']}: \"{c['quote']}\"" for c in r.get("citations") or []]
        L += [f"- {x}" for x in (r["time_bar"], r["percent"], r["note"]) if x]
        L += [f"- Ask the contractor: {f}" for f in r.get("ask_contractor") or []]
        L += [f"- Check internally: {f}" for f in r.get("check_internally") or []] + [f"- Clauses supplied: {', '.join(r['supplied'])}", ""]
    L += ["## Draft reply", ""] + draft_reply(ex, rows).splitlines()
    out = Path(letter_path).with_name(Path(letter_path).stem + "_advice.md")
    out.write_text("\n".join(L), encoding="utf-8")
    Path(letter_path).with_name(Path(letter_path).stem + "_advice.json").write_text(json.dumps({"letter": ex, "claims": rows}, indent=1))
    return out

def score(golden_path):
    """Compare *_advice.json with my own verdicts. A section id such as 'GCC 9' matches any GCC 9.x."""
    gold = json.loads(Path(golden_path).read_text()); rows = []
    has = lambda x, pool: any(p == x or p.startswith(x + ".") for p in pool)
    for f, claims in gold.items():
        got = {r["n"]: r for r in json.loads(Path(f).read_text())["claims"]}
        for g in claims:
            r = got.get(g["n"], {}); cited = [c["clause"] for c in r.get("citations") or []]
            rows.append({"letter": Path(f).stem[-15:-7], "n": g["n"], "position_ok": r.get("position") == g["position"],
                         "amount": r.get("amount_position"), "gold": len(g["clauses"]),
                         "supplied": sum(has(x, r.get("supplied", [])) for x in g["clauses"]),
                         "must": f"{sum(has(x, r.get('supplied', [])) for x in g.get('must', []))}/{len(g.get('must', []))}",
                         "cited": sum(has(x, cited) for x in g["clauses"]),
                         "missing": [x for x in g["clauses"] if not has(x, r.get("supplied", []))],
                         "flags": len(r.get("flags", [])), "seconds": r.get("seconds")})
    df = pd.DataFrame(rows); pd.set_option("display.width", 200)
    print(df.to_string(index=False))
    print(f"\npositions {df.position_ok.sum()}/{len(df)} | my clauses supplied {df.supplied.sum()}/{df.gold.sum()} | "
          f"cited {df.cited.sum()}/{df.gold.sum()} | mean {df.seconds.mean():.0f}s per claim")
    m = [x.split("/") for x in df["must"] if not x.endswith("/0")]
    if m: print(f"must-find supplied {sum(int(a) for a, _ in m)}/{sum(int(b) for _, b in m)}")

def run_ask(ws, llm, question):
    idx = ws.search(question)
    if not idx: return {"covered": False, "answer": "No clause found for this question.", "citations": []}, []
    ids, ctx = ws.context(idx)
    seen = ws.chunks.iloc[idx].groupby("clause").text.apply("\n".join).to_dict()
    system = (f"Answer ONLY from the CLAUSES. {ws.precedence_rule()} Cite the clause id shown in square brackets with key_phrase: ONLY "
              f"THE FIRST 8 WORDS of the sentence relied on, copied exactly. When a higher-priority clause on the same subject is "
              f"supplied, cite it and use its wording. Every number in the answer must appear in a quote. If the clauses do not answer, set covered false. One or two sentences.")
    out = llm.json(system, f"CLAUSES:\n{ctx}\n\nQUESTION: {expand(question, abbr=SITE_ABBR)}", ANSWER_SCHEMA)
    flags, note, _ = check(ws, out, ids, question, seen)
    return {**out, "flags": flags if out.get("covered") else [], "note": note}, ids

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["ingest", "claim", "ask", "score"]); ap.add_argument("target")
    ap.add_argument("--ws", default=""); ap.add_argument("--precedence", help="highest first, e.g. SCC,GCC")
    ap.add_argument("--model", default="", help="default qwen2.5:7b (local) or the provider's default (--api)")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--api", choices=["anthropic", "openai"], help="ONLINE demo mode: send clauses and letter to this API")
    ap.add_argument("--base-url", default="", help="OpenAI-compatible endpoint, e.g. https://api.groq.com/openai/v1")
    ap.add_argument("--online", action="store_true", help="allow the first download of the embedding model")
    ap.add_argument("--limit", type=int, default=0, help="assess only the first N claims (quick timing test)")
    ap.add_argument("--wide", action="store_true", help="also search with the claim summary and a generic exclusion query")
    ap.add_argument("--no-standing", action="store_true", help="ignore the workspace's standing clauses (A/B)")
    a = ap.parse_args()
    t_boot = time.perf_counter()
    if not a.online: os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"
    if a.task == "score": score(a.target); sys.exit()
    if not a.ws: sys.exit("--ws is required")
    ws = Workspace(a.ws)
    if a.task == "ingest":
        ws.ingest(a.target, a.precedence.split(",") if a.precedence else None); sys.exit()
    ws.load()
    if a.mock: llm = MockLLM()
    elif a.api:
        if not (a.model or API_DEFAULT[a.api]): sys.exit("--model is required with --api openai")
        llm = CloudLLM(a.api, a.model or API_DEFAULT[a.api], base_url=a.base_url)
        print(f"  ONLINE: clauses and letter are sent to {llm.label}")
    else: llm = Ollama(a.model or "qwen2.5:7b")
    if ws.standing and a.task == "claim": print(f"  standing clauses: {ws.standing}{' (ignored)' if a.no_standing else ''}")
    print(f"  startup (search model, index): {time.perf_counter() - t_boot:.1f}s")
    if a.task == "claim":
        ex, rows = run_claim(ws, llm, a.target, a.limit, a.wide, not a.no_standing); print("report ->", report(ws, ex, rows, a.target))
    else:
        out, ids = run_ask(ws, llm, a.target); print(json.dumps(out, indent=1), "\nsupplied:", ids)
