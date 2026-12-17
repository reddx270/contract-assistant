"""
contract_app.py -- Streamlit front end for contract_engine.py (M9 capstone).

  cd ~/dsenv
  uv add streamlit python-docx          # once
  uv run streamlit run contract_app.py

Needs contract_engine.py, rag_core.py and glossary.py in the same folder, and Ollama running.
Local engine: fully offline after the models are downloaded.
Cloud engine (demo): `uv add anthropic` (or `openai`); clauses and letter go to the provider.
Every output is a DRAFT for review.
"""
import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import io
import json
import re
import time
from datetime import datetime
from pathlib import Path

import streamlit as st

import contract_engine as ce

WORKSPACES, LETTERS, CONTRACTS = Path("workspaces"), Path("letters"), Path("data_contracts")
for d in (WORKSPACES, LETTERS, CONTRACTS):
    d.mkdir(exist_ok=True)

st.set_page_config(page_title="Contract Assistant", page_icon="📑", layout="wide")


# ---------------------------------------------------------------- cached resources
def ws_stamp(name: str) -> float:
    """Changes when the contract or the standing-clause list changes, so the cache reloads."""
    d = WORKSPACES / name
    return sum(f.stat().st_mtime for f in (d / "clauses.csv", d / "standing_clauses.txt") if f.exists())


@st.cache_resource(show_spinner="Loading the contract and the search model...")
def load_workspace(name: str, stamp: float):
    return ce.Workspace(name, root=str(WORKSPACES)).load()


@st.cache_resource
def load_llm(kind: str, model: str, provider: str = "", key: str = "", base_url: str = ""):
    if kind == "mock":
        return ce.MockLLM()
    if kind == "cloud":
        return ce.CloudLLM(provider, model, api_key=key, base_url=base_url)
    return ce.Ollama(model)


@st.cache_data(ttl=60)
def ollama_models():
    try:
        import ollama
        return sorted(m["model"] for m in ollama.list()["models"]), ""
    except Exception as e:                                       # server not running, or package missing
        return [], str(e)


def workspaces():
    return sorted(p.name for p in WORKSPACES.iterdir() if (p / "config.json").exists())


# ---------------------------------------------------------------- helpers
def letter_text(upload) -> str:
    if upload.name.lower().endswith(".docx"):
        import docx
        return "\n".join(p.text for p in docx.Document(io.BytesIO(upload.getvalue())).paragraphs)
    return upload.getvalue().decode("utf-8", errors="replace")


def letter_stem(text: str) -> str:
    """File name from the letter's reference, else a timestamp."""
    m = re.search(r"Ref[:.\s]*([^\n|]+)", text, re.I)
    raw = m[1].strip() if m else ""
    stem = re.sub(r"[^A-Za-z0-9-]+", "", raw.replace("/", ""))[:60]
    return stem or datetime.now().strftime("letter_%Y%m%d_%H%M%S")


def docx_bytes(text: str) -> bytes:
    import docx
    doc = docx.Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


POSITION_COLOUR = {"ADMISSIBLE": "green", "PARTLY ADMISSIBLE": "orange", "NOT ADMISSIBLE": "red",
                   "NEEDS FACTS": "blue", "NOT COVERED": "gray"}


def render_claim(r: dict):
    with st.container(border=True):
        st.markdown(f"#### {r['n']}. {r['head']}")
        colour = POSITION_COLOUR.get(r.get("position"), "gray")
        amount = f" (claimed {r['amount']})" if r.get("amount") else ""
        st.markdown(f":{colour}[**{r.get('position')}**] · Amount: **{r.get('amount_position')}**{amount}")
        if r["flags"]:
            st.warning("Review required: " + "; ".join(r["flags"]))
        else:
            st.success("Verified: citations found word for word in the clauses supplied")
        st.write(r.get("reasoning", ""))
        for c in r.get("citations") or []:
            role = c.get("role", "").capitalize()
            st.markdown(f"**{c['clause']}** · _{role}_")
            st.caption(f"“{c['quote']}”" if c.get("quote") else "Sentence not found in the clause supplied.")
        for line in (r.get("time_bar"), r.get("percent"), r.get("note")):
            if line:
                st.caption(line)
        a, b = st.columns(2)
        with a:
            if r.get("ask_contractor"):
                st.markdown("**Ask the contractor**")
                st.markdown("\n".join(f"- {x}" for x in r["ask_contractor"]))
        with b:
            if r.get("check_internally"):
                st.markdown("**Check internally**")
                st.markdown("\n".join(f"- {x}" for x in r["check_internally"]))
        st.caption("Clauses supplied: " + ", ".join(r.get("supplied", [])) + f" · {r.get('seconds', 0)} s")


def render_advice(ex: dict, rows: list, key: str):
    n_review = sum(bool(r["flags"]) for r in rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Claims", len(rows))
    c2.metric("Verified", len(rows) - n_review)
    c3.metric("Review required", n_review)
    c4.metric("Time", f"{ex.get('seconds_total', 0) / 60:.1f} min")
    st.caption(f"Letter {ex.get('letter_ref', '')} dated {ex.get('letter_date', '')} from {ex.get('from_party', '')}")
    for r in rows:
        render_claim(r)

    st.subheader("Draft reply")
    st.caption("Built only from checked fields. Edit before issue; paragraphs marked REVIEW REQUIRED need your judgment.")
    text = st.text_area("Draft reply", ce.draft_reply(ex, rows), height=360, key=f"draft_{key}",
                        label_visibility="collapsed")
    d1, d2 = st.columns(2)
    d1.download_button("Download reply (.docx)", docx_bytes(text), file_name=f"{key}_reply.docx",
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
    d2.download_button("Download full advice (.json)", json.dumps({"letter": ex, "claims": rows}, indent=1),
                       file_name=f"{key}_advice.json", mime="application/json")


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📑 Contract Assistant")
st.sidebar.caption("Drafts for review, not legal advice")

names = workspaces()
ws_name = st.sidebar.selectbox("Contract", names, index=0 if names else None, placeholder="Add a contract below")

ENGINES = ["Local (Ollama)", "Cloud API — demo", "Test mode (no LLM)"]
engine = st.sidebar.radio("Engine", ENGINES, help="Local keeps everything on this machine. Cloud is for demos.")
kind = {ENGINES[0]: "local", ENGINES[1]: "cloud", ENGINES[2]: "mock"}[engine]
provider = key = base_url = ""
if kind == "mock":
    model = "mock"
elif kind == "local":
    models, err = ollama_models()
    if models:
        model = st.sidebar.selectbox("Model", models, index=models.index("qwen2.5:7b") if "qwen2.5:7b" in models else 0)
    else:
        model = "qwen2.5:7b"
        st.sidebar.error("Ollama is not reachable. Start it, then reload this page.")
else:
    st.sidebar.warning("**Online.** The retrieved clauses and the letter are sent to the API provider. "
                       "Use only demo or cleared documents.")
    GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
    GEMINI_MODELS = ["gemini-4-hydrogen", "gemini-4-argon"]          # chosen in the M9 bake-off; Claim-14.1 correct
    choice = st.sidebar.selectbox("Provider", ["gemini", "anthropic", "openai"],
                                  format_func={"gemini": "Google Gemini", "anthropic": "Anthropic (Claude)",
                                               "openai": "Other OpenAI-compatible"}.get)
    provider = "anthropic" if choice == "anthropic" else "openai"     # Gemini is called through its OpenAI-style route
    secret = Path("~/.secrets/gemini").expanduser()
    if choice == "gemini":
        base_url = GEMINI_URL
        model = st.sidebar.selectbox("Model", GEMINI_MODELS, help="hydrogen: everyday model, lower cost. argon: faster, costlier.")
        default_key = secret.read_text().strip() if secret.exists() else os.environ.get("GEMINI_API_KEY", "")
        env = "~/.secrets/gemini or GEMINI_API_KEY"
    elif choice == "anthropic":
        model = st.sidebar.selectbox("Model", ["claude-sonnet-5-5", "claude-haiku-5-5"],
                                     help="Sonnet: better judgement. Haiku: faster and cheaper.")
        default_key, env = os.environ.get("ANTHROPIC_API_KEY", ""), "ANTHROPIC_API_KEY"
    else:
        base_url = st.sidebar.text_input("Base URL", "https://api.groq.com/openai/v1")
        model = st.sidebar.text_input("Model", placeholder="model name at that provider")
        default_key, env = os.environ.get("OPENAI_API_KEY", ""), "OPENAI_API_KEY"
    key = st.sidebar.text_input("API key", default_key, type="password",
                                help=f"Read from {env} if present. Kept in memory only, never written to disk.")
    cleared = st.sidebar.checkbox("These documents may leave this machine")
    if not (key and model and cleared):
        st.sidebar.info("Enter the key and model, and tick the box, to use the cloud engine.")
        kind, model = "mock", "mock"                              # nothing is sent until all three are given
        st.sidebar.caption("Running in test mode until then.")

with st.sidebar.expander("Add a contract"):
    st.caption("Word file in which every clause starts with a typed heading such as `GCC 8.1 [Title]`.")
    up = st.file_uploader("Contract (.docx)", type=["docx"], key="contract_upload")
    new_name = st.text_input("Short name", placeholder="sample_tower")
    prec = st.text_input("Order of precedence, highest first", "SCC,GCC")
    if st.button("Add contract", disabled=not (up and new_name)):
        path = CONTRACTS / up.name
        path.write_bytes(up.getvalue())
        try:
            ce.Workspace(new_name, root=str(WORKSPACES)).ingest(path, [p.strip() for p in prec.split(",") if p.strip()])
            st.success(f"Added {new_name}. Select it above.")
            st.rerun()
        except SystemExit as e:                                  # the engine stops with a message on bad input
            st.error(str(e))

if ws_name:
    with st.sidebar.expander("Standing clauses"):
        st.caption("Clauses that bear on most claims under this contract. Supplied to the model for every claim.")
        f = WORKSPACES / ws_name / "standing_clauses.txt"
        current = f.read_text() if f.exists() else ""
        edited = st.text_area("One clause id per line", current, height=150)
        if st.button("Save standing clauses"):
            ids = set(load_workspace(ws_name, ws_stamp(ws_name)).clauses.clause)
            wanted = [l.split("#")[0].strip() for l in edited.splitlines() if l.split("#")[0].strip()]
            bad = [w for w in wanted if w not in ids]
            if bad:
                st.error(f"Not in this contract: {bad}")
            else:
                f.write_text(edited)
                st.success("Saved")
                st.rerun()

# ---------------------------------------------------------------- main
if not ws_name:
    st.info("Add a contract in the sidebar to begin.")
    st.stop()

ws = load_workspace(ws_name, ws_stamp(ws_name))
llm = load_llm(kind, model, provider, key, base_url)
counts = ws.clauses.tier.value_counts().to_dict()
st.title(ws_name.replace("_", " ").title())
st.caption(f"{ws.cfg['source']} · " + ", ".join(f"{v} {k} clauses" for k, v in counts.items())
           + f" · precedence {' > '.join(ws.prec)} · standing clauses: {', '.join(ws.standing) or 'none'}")

if kind == "cloud":
    st.warning(f"Cloud engine ({llm.label}): clauses and letters you assess are sent to the provider.", icon="🌐")

tab_claim, tab_ask, tab_past = st.tabs(["Claim letter", "Ask the contract", "Past advice"])

with tab_claim:
    src = st.radio("Letter", ["Upload", "Paste"], horizontal=True, label_visibility="collapsed")
    text = ""
    if src == "Upload":
        lf = st.file_uploader("Contractor's letter (.txt or .docx)", type=["txt", "docx"])
        text = letter_text(lf) if lf else ""
    else:
        text = st.text_area("Paste the letter", height=250)
    o1, o2 = st.columns(2)
    use_standing = o1.checkbox("Use standing clauses", value=bool(ws.standing), disabled=not ws.standing)
    limit = o2.number_input("Assess only the first N claims (0 = all)", 0, 20, 0)

    if st.button("Assess letter", type="primary", disabled=not text.strip()):
        stem = letter_stem(text)
        path = LETTERS / f"{stem}.txt"
        path.write_text(text, encoding="utf-8")
        wait = "under a minute, claims in parallel" if llm.parallel else "about 2 minutes per claim on this laptop"
        with st.status(f"Assessing with {llm.label}... {wait}", expanded=True) as status:
            t0 = time.perf_counter()
            ex, rows = ce.run_claim(ws, llm, path, limit=limit, standing=use_standing,
                                    say=lambda m: status.write(m.strip()))
            ce.report(ws, ex, rows, path)
            status.update(label=f"Done in {(time.perf_counter() - t0) / 60:.1f} min", state="complete", expanded=False)
        st.session_state["latest"] = (stem, ex, rows)

    if "latest" in st.session_state:
        stem, ex, rows = st.session_state["latest"]
        render_advice(ex, rows, stem)

with tab_ask:
    q = st.text_input("Question about the contract", placeholder="What is the defects liability period?")
    if st.button("Ask", disabled=not q.strip()):
        with st.spinner("Searching the contract and drafting an answer..."):
            st.session_state["answer"] = (q, *ce.run_ask(ws, llm, q))
    if "answer" in st.session_state:
        asked, out, ids = st.session_state["answer"]
        st.markdown(f"**Q:** {asked}")
        (st.warning if out.get("flags") else st.info)(out.get("answer", ""))
        if out.get("flags"):
            st.caption("Review required: " + "; ".join(out["flags"]))
        if out.get("note"):
            st.caption(out["note"])
        for c in out.get("citations") or []:
            st.markdown(f"**{c['clause']}**")
            st.caption(f"“{c.get('quote', '')}”")
        st.caption("Clauses supplied: " + ", ".join(ids))

with tab_past:
    files = sorted(LETTERS.glob("*_advice.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        st.info("No advice saved yet.")
    else:
        pick = st.selectbox("Saved advice", files, format_func=lambda p: f"{p.stem.removesuffix('_advice')} · "
                            f"{datetime.fromtimestamp(p.stat().st_mtime):%d-%b-%Y %H:%M}")
        data = json.loads(pick.read_text())
        render_advice(data["letter"], data["claims"], pick.stem.removesuffix("_advice") + "_past")
