# Contract Assistant

An offline-first AI assistant that assesses contractor claims against a construction contract and drafts clause-cited replies — quotes and numbers are checked by Python against the contract, and anything it cannot verify is flagged for review.

> **Advisory Notice:** Every output is a **DRAFT** for review by qualified contracts staff, not legal advice.

![Claim assessment in the app](docs/screenshot.png)

---

## 1. The Problem

Construction projects are bound by dense contracts — often hundreds of pages — spanning General Conditions (GCC), Special Conditions (SCC), document precedence rules, and statutory requirements.

* **Site reality:** Execution teams rarely have time to cross-reference every clause during active operations, yet changing site conditions generate frequent claims from different contractors. Replies vary with whoever drafts them.
* **Confidentiality constraint:** Contracts and claim correspondence are proprietary. Sending them to external parties or cloud services for evaluation is often restricted or inadvisable.

**Contract Assistant** helps engineers and project managers evaluate claims in-house, query the contract, and draft structured, clause-driven responses within organisational privacy constraints.

---

## 2. What It Does

Designed as an advisory and educational tool for project teams, the app provides three core functions:

1. **Ask the Contract:** Query specific terms (e.g. DLP, LD caps, notice periods) and receive grounded, clause-cited answers.
2. **Assess a Claim:** Extract individual claim heads from a contractor's letter (`.txt` or `.docx`), retrieve the governing clauses, and evaluate entitlement and quantum separately.
3. **Draft a Reply:** Assemble an editable response (`.docx`, with a `.md` / `.json` audit report) built only from checked fields, with `[REVIEW REQUIRED before issue]` stamped wherever evidence is incomplete.

---

## 3. How It Works

LLMs are strong at reading and reasoning, but unreliable at arithmetic, date comparisons, exact quoting, and respecting document precedence. This system splits the work: **the LLM reasons, and Python verifies.** The model must point to a clause and a key phrase; code then finds the full sentence in the contract, confirms every number appears in a quoted sentence, applies SCC-over-GCC precedence, and does the date and percentage arithmetic. Anything that fails is flagged rather than passed through.

### Pipeline Architecture

```mermaid
flowchart TD
  A[Contract .docx] --> B[parse_clauses + split_body, under 900 chars]
  B --> C[(workspaces/ws: clauses.csv, config.json, emb_hash.npy)]
  D[Claim letter] --> E[1. LLM claim extraction]
  E --> F[2. Hybrid retrieval<br/>glossary expansion, stemmed BM25 + all-mpnet-base-v2 RRF,<br/>SCC over GCC tiers, cross-references, standing clauses]
  C --> F
  F --> G[3. LLM claim assessment<br/>position, amount, cited clauses + roles]
  G --> H{4. Python verifier - no LLM<br/>verbatim quotes, clause IDs, numbers,<br/>time-bar dates, percentages, citation roles}
  H -->|pass| I[VERIFIED draft reply .docx + audit report]
  H -->|fail| J[REVIEW REQUIRED + reasons]
```

### Main Components

| Component | Role |
| :--- | :--- |
| `contract_app.py` | Streamlit front end: Local (Ollama), opt-in Cloud API (demo), and Test modes. |
| `contract_engine.py` | Core CLI and engine: `.docx` ingestion, hybrid retrieval, LLM orchestration, deterministic verifier, and scoring. |
| `rag_core.py` | Clause parsing, stemmed BM25 (`nltk` Snowball) and Reciprocal Rank Fusion retrieval primitives. |
| `glossary.py` | Construction abbreviation expansion (`EOT`, `DLP`, `BOQ`, `LD`, …) with ambiguity guards. |
| `gemini_probe.py` | Diagnostic: checks which Gemini models and routes an API key can use. |
| **Ollama / Cloud LLM** | Local `qwen2.5:7b` (default, fully offline) or opt-in cloud APIs (Gemini, Anthropic, OpenAI-compatible) for faster, parallel demos. |

---

## 4. Evaluation

The built-in benchmark compares generated `*_advice.json` files with human-verified ground truth:

```bash
uv run contract_engine.py score samples/golden_claims.json
```

Four metrics:

* **Position accuracy:** exact match on entitlement (`ADMISSIBLE`, `PARTLY ADMISSIBLE`, `NOT ADMISSIBLE`, `NEEDS FACTS`, `NOT COVERED`).
* **Clause recall and must-find coverage:** share of reference clauses retrieved (`supplied`) and explicitly cited (`cited`), with prefix matching (`GCC 9` matches `GCC 9.x`).
* **Flag rate:** how often the verifier stamps `[REVIEW REQUIRED]`.
* **Latency:** seconds per claim.

### Results

**Golden set:** 4 claim letters, 8 claims, 22 reference clauses. Verdicts and clauses were written by a practising contracts reviewer **before** the engine was run on them (`samples/golden_claims.json`, `samples/letters/`).

| Metric | gemini-4-hydrogen (cloud) | qwen2.5:7b (local) |
| :--- | :---: | :---: |
| Entitlement position matches reviewer | **8 / 8** | 7 / 8 |
| Reference clauses retrieved (supplied) | 18 / 22 | 19 / 22 |
| Reference clauses cited | **15 / 22** | 8 / 22 |
| Must-find clauses retrieved | 3 / 3 | 3 / 3 |
| Flagged for review | 0 / 8 | 2 / 8 |
| Time | 30–95 s per letter (claims in parallel) | ~2.4 min per claim (laptop CPU) |

**The verifier caught the error.** The local model got one verdict wrong (Claim-15, item 1), and the Python verifier flagged that answer for review. In both runs, no incorrect verdict was marked VERIFIED.

Retrieval is the same in both columns; the gap is in reasoning — the larger model uses far more of the clauses it is given. Eight claims show that the method works; they are not a general accuracy figure.

---

## 5. Known Limitations

* **Retrieval sets the ceiling:** 4 of 22 reference clauses were never retrieved (`GCC 11.1`, `6.7`, `8.6`, `9.6`); no model can cite what it is not given.
* **Run-to-run variation:** citations shift by about one clause between identical runs, and latency varies 2–3×.
* **Model size matters:** a 7B local model (`qwen2.5:7b`) mostly reaches the right verdict but cites thinly (8 / 22 reference clauses).
* **Not everything can be verified:** the notice time-bar is tested only when the letter states an event date; otherwise it is reported as "Not tested".
* **Input format:** English Word files (`.docx`) with typed headings such as `GCC 8.1 [Title]`. PDF and scanned inputs are not supported yet.
* **Small test set:** 8 claims.
* **Advisory only:** outputs are drafts for review by qualified contracts staff, not legal advice.

---

## 6. Quick Start

### Prerequisites
* Python 3.10+ (tested on 3.12) and [`uv`](https://docs.astral.sh/uv/)
* [Ollama](https://ollama.com/) installed and running

```bash
# 1. Install (CPU-only PyTorch, see pyproject.toml) and pull the local model
uv sync
ollama pull qwen2.5:7b

# 2. Ingest the sample contract and its standing clauses
uv run contract_engine.py ingest samples/Sample_Contract_GCC_SCC.docx --ws sample_tower --precedence SCC,GCC
cp samples/standing_clauses.txt workspaces/sample_tower/

# 3. First query: --online once, to download the embedding model (~420 MB). Fully offline after that.
uv run contract_engine.py ask "What is the DLP?" --ws sample_tower --online

# 4. Launch the app
uv run streamlit run contract_app.py
```

### CLI

```bash
# Assess a claim letter (writes Claim-14_advice.md / .json next to it)
uv run contract_engine.py claim samples/letters/Claim-14.txt --ws sample_tower

# Ask a question
uv run contract_engine.py ask "What is the notice period for claims?" --ws sample_tower

# Score, after running all four sample letters
uv run contract_engine.py score samples/golden_claims.json
```

### Cloud demo mode (optional)

```bash
uv sync --extra cloud
```

In the app, choose **Cloud API — demo** in the sidebar, or from the CLI:

```bash
export OPENAI_API_KEY=<your Gemini key>
uv run contract_engine.py claim samples/letters/Claim-15.txt --ws sample_tower --api openai \
  --base-url https://generativelanguage.googleapis.com/v1beta/openai/ --model gemini-4-hydrogen
```

> **Warning:** in cloud mode the retrieved clauses and the claim letter are sent to the API provider. Use it only with documents cleared for that. Production use is the local mode.

---

## 7. Sample Data

The sample contract and claim letters in `samples/` are generic; all project and party names are fictitious.

## 8. Licence

MIT — see [LICENSE](LICENSE).

## 9. About

Built as the **Module 9 (NLP) capstone** of a self-directed path from civil engineering to machine-learning practice, focused on practical, high-trust applications in construction contract administration.
