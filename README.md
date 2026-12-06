# ARA — Autonomous Research Agent

> **Evidence-driven research from question to conclusion**

🔗 **Live Deployment:** [https://ara-research-agent.onrender.com/](https://ara-research-agent.onrender.com/)

ARA (Autonomous Research Agent) is a single-user, multi-agent research application that turns a research question into a structured plan, retrieves and chunks academic & web sources, extracts quote-grounded evidence, validates claims against raw source text, and synthesizes an HTML, Markdown, and JSON report with deterministic citations.

```
     █████╗  ██████╗   █████╗ 
    ██╔══██╗ ██╔══██╗ ██╔══██╗
    ███████║ ██████╔╝ ███████║
    ██╔══██║ ██╔══██╗ ██╔══██║
    ██║  ██║ ██║  ██║ ██║  ██║
    ╚═╝  ╚═╝ ╚═╝  ╚═╝ ╚═╝  ╚═╝

       AUTONOMOUS RESEARCH AGENT
   Evidence-driven research from question to conclusion
```

---

## 🌟 Core Application

- **Web Interface (`ui/app.html` + `ui/server.py`):** Single-page research web interface served by Flask (`http://localhost:5000` locally, or live on Render at [ara-research-agent.onrender.com](https://ara-research-agent.onrender.com/)) with real-time Server-Sent Events (SSE) progress streaming via `/api/stream`.
- **Developer CLI (`main.py`):** Rich-powered terminal interface for interactive or single-command research runs, plus a full 4-phase offline `--demo` mode and a Phase 2 semantic indexing demo (`demo_semantic_pipeline.py`).
- **Unified Orchestration (`search_agent/orchestrator.py`):** Both the Flask web UI and the CLI run the same 4-phase `ResearchOrchestrator` pipeline, persisting session artifacts under `data/`.

---

## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Language & Runtime** | Python 3.11+ (`python:3.12-slim` in Docker), `asyncio` |
| **LLM & Embeddings** | Google Gemini (`google-genai` SDK, `gemini-embedding-001`), Pydantic (`response_schema` constrained decoding) |
| **Search & Academic APIs** | Tavily (`tavily-python`), OpenAlex, Semantic Scholar, Europe PMC, ar5iv / arXiv HTML5, Unpaywall |
| **Document Parsing & IR** | `pypdf`, 5-stage Porter Stemmer, Robertson–Spärck Jones BM25, cosine similarity, 350-word passage chunking |
| **Web UI & Backend** | `ui/app.html` served by Flask + Flask-CORS (`ui/server.py`), Server-Sent Events (`/api/stream`) |
| **CLI & Report Rendering** | Rich (terminal UI), Jinja2 (`templates/report.html.jinja2`) |
| **Storage & Caching** | SQLite (WAL-backed `MultiTierCache` in `data/ara_cache.sqlite`), JSON checkpoints & artifacts |
| **Deployment & Testing** | Docker, Docker Compose, Render ([ara-research-agent.onrender.com](https://ara-research-agent.onrender.com/)), `pytest` |

---

## 🏗️ Architecture & Pipeline

Both `main.py` and `ui/server.py` execute the same 4-phase pipeline via `ResearchOrchestrator` (`search_agent/orchestrator.py`), backed by `MultiTierCache` (`data/ara_cache.sqlite`), 3-phase `CheckpointManager`, and `RunProfiler` (`data/metrics/`):

```text
                        User Research Topic / Hypothesis
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 1: RESEARCH PLANNING & CRITIQUE                                       │
│ • Hypothesis generation (working & competing) & falsification criteria      │
│ • Question decomposition & evidence sufficiency quotas (`planner/`)         │
│ • Plan quality review & contract enforcement (`PlanCritic`, `validation/`)  │
│ ➔ Emits: data/research_plan.json + Phase 1 checkpoint                       │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 2: MULTI-PROVIDER SEARCH, FULL-TEXT RESOLUTION & SEMANTIC INDEXING    │
│ • Concurrent `asyncio.gather()` search across 4 configured providers:       │
│   ├─ Tavily (web search; requires `TAVILY_API_KEY`)                         │
│   ├─ OpenAlex (academic graph; no key required)                             │
│   ├─ Semantic Scholar (graph + web fallback; optional S2 API key)           │
│   └─ Europe PMC (biomedical/life-sciences REST API; no key required)        │
│ • Multi-key deduplication (DOI, arXiv ID, URL, Title) & `MultiTierCache`    │
│ • Full-text resolution: ar5iv / arXiv HTML5, Unpaywall DOI OA, `pypdf`      │
│ • 6-Step IR & Two-Stage Filtering: BM25 (500 -> 35) -> Dense + Zero-Shot    │
│   Vector Similarity Gating (-> 10) -> 350-word overlapping passage chunks   │
│ ➔ Emits: Phase 2 passages & source checkpoint                               │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 3: EVIDENCE EXTRACTION, 5-GATE EVL & VERIFICATION                     │
│ • Pydantic `FindingExtractionModel` constrained decoding (`response_schema`)│
│ • 5-Gate Evidence Validation Layer (EVL): variable alignment, verbatim      │
│   quote provenance, quantitative grounding, counter-evidence, clustering    │
│ • `ClaimVerifier` numerical grounding, deduplication & contradiction checks │
│ • Sufficiency evaluation (triggers autonomous re-search loop if unmet)      │
│ ➔ Emits: data/research_evidence.json + Phase 3 checkpoint                   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│ PHASE 4: CALIBRATED SYNTHESIS & REPORT GENERATION                           │
│ • `CalibratedSynthesizer` (Epistemic Confidence Score & unified summary)    │
│ • Deterministic numerical citations [1], [2], ...                           │
│ • Multi-format artifact generation:                                         │
│   ├─ data/research_report.html (Jinja2 primary academic report)             │
│   ├─ data/research_report.md   (Markdown document)                          │
│   └─ data/research_report.json (Machine-readable report graph)              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### How the 4 Search Providers Are Used
- **Tavily** (`TAVILY_API_KEY` required): General web and technical discovery across sub-questions.
- **OpenAlex** (no key required): Primary scholarly metadata and citation graph discovery.
- **Semantic Scholar** (`SEMANTIC_SCHOLAR_API_KEY` optional): Dual-mode scholarly search with autonomous web discovery fallback if rate-limited (HTTP 429).
- **Europe PMC** (no key required): Biomedical and life-sciences abstract and full-text REST retrieval.

---

## 🚀 Quick Start

### 1. Prerequisites

- Python 3.11+
- Virtual environment recommended

### 2. Installation

```bash
git clone https://github.com/thakuryash060/Autonomous-Research-Report-Agent.git
cd Autonomous-Research-Report-Agent

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

# Install dependencies (or use pinned lockfile: pip install -r requirements-lock.txt)
pip install -r requirements.txt
```

### 3. Configure API Keys

Create a `.env` file in the project root (see `.env.example`):

```env
# Required for LLM planning, extraction, and synthesis
GEMINI_API_KEY=your_gemini_api_key

# Required for web search & academic discovery
TAVILY_API_KEY=your_tavily_api_key

# Optional: Semantic Scholar API Key (elevates rate limits)
SEMANTIC_SCHOLAR_API_KEY=your_s2_api_key

# Optional: Latency profiling & cache toggle
ARA_ENABLE_LATENCY_PROFILING=true
ARA_DISABLE_CACHE=0
```

> **Note:** ARA operates without `SEMANTIC_SCHOLAR_API_KEY`, falling back to autonomous web discovery if rate limits are encountered.

---

## 💻 Running the Application

### 1. Web UI (Flask)

Start the Flask server serving `ui/app.html`:

```bash
python -m ui.server
```

Then open `http://localhost:5000` in your browser (or use the live Render deployment at [https://ara-research-agent.onrender.com/](https://ara-research-agent.onrender.com/)).

### 2. CLI Usage

```bash
# Interactive developer prompt
python main.py

# Direct topic execution
python main.py "Under what conditions does retrieval-augmented generation reduce hallucination in large language models?"

# Full 4-phase offline demo (no API keys or network required; opens HTML report)
python main.py --demo

# Interactive Phase 2 semantic indexing & passage chunking console demo
python demo_semantic_pipeline.py
```

### 3. Docker Compose

```bash
docker compose up --build -d
```

This builds and starts the `api` container (`python -m ui.server`) mapped to `http://localhost:5000` with `./data:/app/data` persisted.

### 4. Render Deployment

**Live URL:** [https://ara-research-agent.onrender.com/](https://ara-research-agent.onrender.com/)

Set `GEMINI_API_KEY` and `TAVILY_API_KEY` (plus optional `SEMANTIC_SCHOLAR_API_KEY`) in Render's **Environment Variables**. Verify configuration via `GET /api/status` (`"gemini": true`, `"tavily": true`) and observe live discovery progress over `/api/stream`.

---

## 📄 Research Artifacts

Every research run writes synchronized artifacts under `data/`:

| Artifact | Format | Description |
|---|---|---|
| [`data/research_report.html`](data/research_report.html) | HTML5 | **Primary human artifact**, rendered via Jinja2 (`templates/report.html.jinja2`) with deterministic citations `[1]`, canonical DOI/arXiv links, quantitative tables, and counter-evidence callouts. |
| [`data/research_report.md`](data/research_report.md) | Markdown | Portable markdown synthesis report with bibliography. |
| [`data/research_report.json`](data/research_report.json) | JSON | Machine-readable report graph with metadata, executive summary, and claim-evidence mappings. |
| [`data/research_evidence.json`](data/research_evidence.json) | JSON | Granular evidence repository with verbatim quotes, confidence scores, and methodology ratings. |
| [`data/research_plan.json`](data/research_plan.json) | JSON | Decomposed research plan, competing hypotheses, falsification criteria, and sufficiency quotas. |

---

## 📊 Reliability Evaluation & Known Limitations

ARA includes an offline, reproducible **24-question held-out benchmark** across 3 domains (*AI & Systems*, *Clinical Medicine*, *Economics & Climate Policy*) using frozen source documents and deterministic sparse embeddings (`gemini_client=None`).

- 📄 **Full Benchmark Report:** [evaluation_logs/BENCHMARK_REPORT.md](evaluation_logs/BENCHMARK_REPORT.md)

```bash
# Reproduce the held-out benchmark, ablations, and failure examples offline
python -m verifier.reliability_benchmark --check --write-report evaluation_logs/BENCHMARK_REPORT.md
```

### Measured Benchmark Results

| Metric | Measured Score | Notes |
|---|---|---|
| Citation Precision (post-validation) | **100.00%** | Up from **90.48%** pre-validation |
| Numerical Grounding Accuracy | **97.56%** | Fail-closed `ClaimVerifier.verify_quantitative_numbers` |
| Contradiction Detection | **66.67% F1** | **50.00% Precision** (TP=6, FP=6), **100.00% Recall** (FN=0, TN=12) |
| Insufficient-Evidence Rejection Rate | **66.67%** | EVL Gate 1 + `ClaimVerifier` |
| Retrieval Ablation (Hybrid vs. BM25-Only) | **MRR +0.0209** | Precision@2: `0.8542` (both), Recall@2: `0.9792` (both), MRR: `0.9792` vs. `0.9583` |
| Validation Ablation (With vs. Without EVL) | **-8.41% unsupported** | Unsupported claim rate drops `14.29% -> 5.88%`; valid evidence retention drops `100.00% -> 88.89%` |

### Runtime & Latency Profiling (`RunProfiler`)

`search_agent/latency_profiler.py` records per-stage wall-clock timings, execution counters, and LLM observability to `data/metrics/profile_run_*.json`. Below is a sample completed run (*"Do urban trees cool streets more effectively than shade structures during heat waves..."*, total wall-clock time **`265.20s`**, unattributed **`0.92%`**):

| Stage / Metric | Measured Value | Notes |
|---|---|---|
| `planning` | `9.26s` (`3.49%`) | Initial research plan & hypothesis generation |
| `multi_provider_search` | `11.06s` (`4.17%`) | `16` Tavily, `10` OpenAlex, `10` Semantic Scholar requests |
| `deduplication_and_ranking` | `32.54s` (`12.27%`) | BM25 + embedding similarity ranking |
| `content_retrieval` | `30.61s` (`11.54%`) | `2` PDF downloads + web/full-text extraction |
| `evidence_extraction` | `35.22s` (`13.28%`) | `26` EVL validations |
| `targeted_research_rounds` | `120.95s` (`45.61%`) | `1` autonomous re-search round |
| `contradiction_and_synthesis` | `58.32s` (`21.99%`) | Contradiction check + calibrated synthesis (`0.01s` HTML render) |
| **LLM & Cache Telemetry** | `8` calls / `46,857` tokens | `14` attempts (`6` retries, `4` fallbacks, `2.31s` backoff); `7` cache hits / `85` misses |

### Current Limitations & Observed Failure Cases
- **Contradiction False Positives (`AI-03`, `AI-04`, `MED-03`, `MED-04`):** `detect_empirical_contradictions()` currently flags `stance_opposition` on *apparent disagreements* without accounting for differences in study populations or evaluation metrics (resulting in 50.00% contradiction precision).
- **Over-Strict EVL Gate 1 Rejections (`AI-08`, `MED-03`):** Valid evidence was rejected due to strict keyword/marker rules (e.g., missing comparative reasoning indicators or disqualified biological/medical markers), contributing to the 11.11% drop in valid evidence retention.
- **Insufficient-Evidence Leakage & Grounding Mismatch (`AI-05`, `MED-05`):** One unsupported finding survived on an insufficient-evidence question (`AI-05`), and one quantitative grounding mismatch occurred (`MED-05`).
- **Single-User Architecture:** Session state and artifacts are stored locally under `data/`.

---

## 🧪 Testing

Run the automated test suite locally to verify behavior in your environment (last verified run: `pytest -q` → `232 passed in 10.02s`; see `.github/workflows/tests.yml` for CI checks):

```bash
# Run the full test suite
pytest

# Run specific subsystems
pytest tests/test_reliability_benchmarks.py -v
pytest tests/test_evidence_validation_layer.py -v
pytest tests/test_semantic_indexer.py -v
pytest tests/test_cli_ui.py tests/test_html_report_and_demo.py -v
```

---

## 📁 Repository Structure

```text
Autonomous-Research-Report-Agent/
│
├── ui/                         # Web Dashboard & Flask Server
│   ├── app.html                # Single-page research web interface
│   └── server.py               # Flask server with ResearchOrchestrator & /api/stream SSE
│
├── cli/                        # Terminal CLI UI (Rich-based)
├── demo/                       # Offline 4-phase demonstration engine (`main.py --demo`)
├── templates/                  # Jinja2 HTML/CSS report template (`report.html.jinja2`)
├── reports/                    # Jinja2-backed HTML report renderer
├── planner/                    # Phase 1: Question decomposition & plan validation
├── critique/                   # Phase 1: PlanCritic falsification & quota review
│
├── search_agent/               # Phase 2 & 3: Retrieval, Semantic Indexing & Evidence Engine
│   ├── orchestrator.py         # Unified ResearchOrchestrator for CLI & Flask UI
│   ├── researcher.py           # Async asyncio.gather() multi-provider search pipeline
│   ├── source_providers.py     # OpenAlex, Semantic Scholar & Europe PMC REST APIs
│   ├── content_retriever.py    # Parallel PDF parser, ar5iv HTML5 & Unpaywall DOI OA resolver
│   ├── semantic_indexer.py     # 6-step IR pipeline, Porter stemmer, BM25 & passage chunker
│   ├── ranking/                # Source classification, quality tiers & zero-shot scoring
│   ├── extraction/             # Pydantic FindingExtractionModel & quantitative grounding
│   ├── evidence_extractor.py   # Constrained decoding (response_schema) & routing
│   ├── evidence_validator.py   # 5-Gate EVL validation & quote provenance
│   ├── evidence_sufficiency.py # Sufficiency evaluation & re-search triggers
│   ├── cache_manager.py        # Thread-safe MultiTierCache (Search, Content, Embeddings)
│   ├── latency_profiler.py     # RunProfiler wall-clock timing & LLM observability
│   └── checkpoint_manager.py   # 3-phase state checkpointing & crash resumption
│
├── verifier/                   # Fail-closed ClaimVerifier, held-out corpus & benchmark suite
├── synthesizer/                # Phase 4: CalibratedSynthesizer & Epistemic Confidence Score
├── data/                       # Generated research artifacts, cache & checkpoints
├── evaluation_logs/            # Held-out benchmark & ablation report (BENCHMARK_REPORT.md)
├── tests/                      # Automated pytest suite
├── Dockerfile                  # Container image running `python -m ui.server`
├── docker-compose.yml          # Docker Compose definition for the `api` service
├── demo_semantic_pipeline.py   # Interactive Phase 2 IR & passage chunking console demo
├── main.py                     # CLI entrypoint
├── requirements.txt            # Project dependencies
└── requirements-lock.txt       # Pinned dependency lockfile
```

---

## 👥 Team

| Member | Focus Area |
|---|---|
| **Yash Thakur** | Research Planning & Problem Decomposition (Phase 1) |
| **Sumit Kumar** | Search Pipeline & Evidence Extraction (Phase 2) |
| **Kanishk Vikram Singh** | Evidence Validation, Epistemics & Re-search (Phase 3) |
| **Devansh Saini** | Synthesis, Evaluation, CLI UI & HTML Reports (Phase 4) |

---

## 📄 License

This project is developed for academic research, benchmarking, and educational purposes.
