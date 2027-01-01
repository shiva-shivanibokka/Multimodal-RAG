# Multimodal RAG — Trust Layer for Scanned Enterprise Documents

> [!IMPORTANT]
> **The hosted demo is temporary.** This project's backend runs on Google Cloud
> Run under a Google Cloud free trial that ends **around 19 September 2026**.
> When the trial closes the service is stopped, and every `run.app` link below
> stops responding. The hosted frontend will keep loading after that date, but it
> will not be able to reach its API, so it will show no data.
>
> Nothing in this repository depends on that. The code, tests and results are
> complete, and the instructions below run the whole thing locally.


![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![Next.js App Router](https://img.shields.io/badge/Next.js-App_Router-000000)

**Don't trust the LLM — verify it.** A document-QA system that answers
only what your documents actually support: every claim is checked against
retrieved evidence with an NLI model before it reaches you, answers refuse
outright when the grounding isn't there, table math is computed from the
parsed data instead of guessed by the LLM, and every citation points at an
exact pixel region on the source page.

## Correction

**The refusal accuracy of 0.79 that this project reported is the class prior,
not a measurement of the refusal gate.** It is the accuracy of never refusing
anything, on a question set that was 79% answerable. The committed benchmark
artifact still records it — `backend/eval/report.json` has
`refusal_accuracy: 0.789` for the dense, hybrid and caption modes — and it is
left there on purpose, so the record shows what was claimed and what replaced
it.

Re-measurement shows the gate does not refuse at all. At the shipped
`retrieval_min_score = 0.25`:

| | measured |
|---|---|
| questions refused at the shipped threshold | **0 of 145** (107 answerable + 38 out-of-corpus) |
| lowest gate score on *any* of the 189 scored questions | **0.420**, against a threshold of **0.25** |
| gate AUROC vs 30 hard out-of-corpus questions | **0.302**, 95% CI **[0.198, 0.404]** |
| a signal the system computes and discards (bge-reranker top-1) | **0.632**, 95% CI **[0.538, 0.724]** |

The threshold sits below the entire observed score range, so nothing can ever
fall under it and any accuracy the gate reports is fixed by the class balance
alone.

**The gate is worse than a coin flip at the job it exists to do, and the whole
interval says so.** Its AUROC against the 30 hard out-of-corpus questions —
questions that name real corpus entities but ask for facts the corpus does not
contain — is 0.302, and the **entire 95% interval [0.198, 0.404] lies below
0.5**. This is not an inconclusive result near chance: the gate reliably scores
unanswerable questions *higher* than answerable ones (median 0.707 vs 0.639),
because what it measures is topical similarity, not answerability. Naming a real
entity raises the score whether or not the answer is present.

The system already computes a better signal and throws it away. The
bge-reranker cross-encoder runs in production (`backend/app/generate/answer.py:132`)
but refusal is gated on the dense cosine instead
(`answer.py:129`); the reranker's own top-1 score reaches AUROC 0.632
[0.538, 0.724] on the identical inputs — the only signal measured here whose
interval sits clear of chance.

Reproduce with `python eval_sop/03_refusal.py`; the figures above are read from
`eval_sop/results/refusal_selective_prediction.json` and
`eval_sop/results/gate_scores.json`. Full analysis, including the AUROC of 0.91
against *trivially* off-topic questions — the gate's one real success — is in
[`RESULTS.md`](RESULTS.md) §2.2.

### Recruiter TL;DR

- Full-stack multimodal RAG system (Next.js/Vercel + FastAPI/ML on Google
  Cloud Run's free tier) that ingests scanned PDFs/images — OCR, table
  extraction, layout-aware chunking — and answers questions with pixel-level
  citations.
- The hard problem solved: making an LLM's answer *trustworthy* rather than
  just plausible — a post-hoc NLI faithfulness gate verifies every **generated**
  claim against retrieved evidence and forces a refusal when nothing is
  actually grounded, and numeric table questions bypass the LLM entirely in
  favor of exact pandas arithmetic. **How well that gate actually works is
  measured, and the answer is unflattering — see the next section.** Note that
  those two sentences describe two different paths, and the second one skips the
  first: a table answer is not generated, so the gate never sees it, and
  `table_answer.py:149` marks its claim `supported=True, score=1.0` by
  construction. This bullet put the gate and the shortcut side by side and read
  as though the gate covered both. It does not, and the shortcut is the path
  with a known wrong answer (`RESULTS.md` §2.4, F2).
- Impact, as re-measured in [`RESULTS.md`](RESULTS.md) on 151 DocVQA-derived
  questions over a 40-page corpus: the production hybrid+rerank retrieval gets
  **R@1 0.623 [0.543, 0.702] on all 151 questions**, or **0.832 [0.757, 0.897]
  on the 107** that survive an ambiguity filter. Retrieval is the part that
  holds up. Its margin over a plain **BM25** baseline does not: **+0.037
  [−0.028, 0.103]** on the filtered set, an interval that includes zero. CLIP
  cross-modal retrieval does lose badly to text on these scans (R@1 0.290 vs
  0.832), a tradeoff this repo measures rather than assumes.
- The trust layer is the weak part. The shipped refusal gate **refuses
  nothing**, and the faithfulness gate was **never measured end to end**.
  Both are quantified below and in `RESULTS.md`.

> **Measured evaluation: [`RESULTS.md`](RESULTS.md)** — an independent re-measurement
> of every claim above, and the one that matters most is negative. **The shipped
> refusal gate does not refuse.** At the shipped `retrieval_min_score = 0.25` it
> refused **0 of 145** questions (107 answerable + 38 out-of-corpus) in the
> dense, hybrid and caption modes, because the threshold sits *below the entire
> observed score range* — answerable questions score 0.465–0.825 and trivial
> out-of-corpus ones 0.42–0.61. Any "refusal accuracy" it reports is therefore
> just the class prior: 0.738 on these 145, and the committed benchmark's 0.789
> was the same thing on its own 38 questions (30/38).
>
> The gate separates answerable questions from *trivially* off-topic ones
> (AUROC **0.91**) and not from hard ones (AUROC **0.30** — *below chance*,
> because hard out-of-corpus questions score **higher** than real ones, median
> 0.706 vs 0.639). That shows the gate measures topical similarity rather than
> answerability. The hard set was built by an LLM to name corpus entities, so
> that number depends on how it was constructed, and `RESULTS.md` says so.
>
> Two further corrections: the reported "citation accuracy" was recall@1 under
> another name, and **end-to-end faithfulness was never measured** — the
> committed report carries `"faithfulness": null`. The gate *has* since been
> validated against human labels on RAGTruth, and that result is also negative:
> used as production uses it, it would **refuse 46% of answers, 79% of those
> refusals landing on answers human annotators found fully faithful**, while
> still missing 39% of hallucinated ones. It ranks claims better than chance
> (AUROC 0.74); the 0.5 threshold is simply in the wrong place.
>
> Also measured: **the hybrid gate never uses its BM25 term.**
> `bm25_normalized_top1` peaks at 0.046 while dense is always ≥ 0.42, so
> `max(dense, bm25_norm)` equals dense on 189/189 questions — the lexical
> rescue is inert at this corpus scale.

**Demo status**, as of 8 October 2026:

| Component | URL | State |
|---|---|---|
| Frontend (Next.js on **Vercel**) | [multimodal-rag-plum.vercel.app](https://multimodal-rag-plum.vercel.app) | **up** — loads, and reports the dead backend rather than hanging |
| Backend (FastAPI on **Google Cloud Run**) | `multimodal-rag-backend-…us-central1.run.app` | **gone** — the Google Cloud free trial behind it closed |
| Recorded evaluation | [multimodal-rag-replay.vercel.app](https://multimodal-rag-replay.vercel.app) | **up** — needs no backend |

Uploading a document and asking a question needs the backend, so those cannot
work. Everything the demo *measured* survives, served from `eval_sop/results/`
with no server at all: retrieval over **151** queries
(`retrieval_per_query.json`), the refusal gate scored on **189** items
(`gate_scores.json`), and generation across **three seeds** (0, 1, 2 — 252
records each, `generation_…T0.7.jsonl`). Those are three different counts
because they are three different evaluations, not one set of 189.

This line used to read "**Live demo:** frontend — … · backend — …", listing the
backend as a live link while every request to it returned 503.

---

## The problem

"Chat with your PDF" tools are everywhere, and they share the same failure
mode: the LLM is trusted to both *find* the answer and *report on its own
correctness*, with no independent check in between. Concretely, on real
scanned enterprise documents (not clean born-digital text):

- A raw LLM **can't self-verify** — it will confidently state something
  the source document doesn't actually say, because generation and
  fact-checking are the same forward pass.
- It **can't give pixel-level attribution** — "page 4" is not proof; a
  reader can't tell if the model is citing the right paragraph, the wrong
  one, or nothing at all.
- It **misreads scanned tables** — OCR'd numbers in a photographed or
  scanned table are exactly the kind of input a language model will
  "helpfully" round, transpose, or miscompute rather than read literally.
- It **confabulates when the answer isn't there** — asked something the
  document never covers, most chat-with-PDF tools answer anyway, because
  nothing in the pipeline is designed to say "no."

This project is built to close each of those gaps specifically, not to be
a faster or prettier version of the same architecture.

## The five differentiators

1. **Faithfulness firewall.** Every generated answer is split into
   individual claims, and each is scored against the retrieved evidence by
   a cross-encoder NLI model (`cross-encoder/nli-deberta-v3-base`). If not
   a single claim is entailed by the evidence, the response is overridden
   to `refused=True` — a hallucinated answer never reaches the user framed
   as fact. (`backend/app/verify/nli.py`, wired into
   `backend/app/generate/answer.py`.)
2. **Score-gated refusal — architecturally, but not calibrated.** Refusal
   isn't just an LLM prompt instruction ("say you don't know"): before any
   generation call, the top-1 retrieval score for the active mode is checked
   against `retrieval_min_score`, and below threshold the system refuses
   without spending an LLM call. Refusal happens at two independent points:
   pre-generation (no grounding found) and post-generation (grounding found,
   but the model's answer wasn't entailed by it).
   **The threshold is not calibrated, and the word is deliberately avoided
   here.** At the shipped 0.25 it sits below every observed score, so the
   pre-generation gate fires on 0 of 145 questions — see
   [`RESULTS.md`](RESULTS.md) §2.2. Even a cutoff *learned* on held-out folds
   reaches only 0.518 ± 0.010 balanced accuracy against all out-of-corpus
   questions, and its plain accuracy (0.717 ± 0.004) is **below** the
   always-answer baseline of 0.738. The reranker score, which is not shipped
   as the gate, separates them far better (AUROC 0.632 vs 0.302).
3. **Deterministic table math.** If the top retrieved chunk is a table and
   the question is a numeric aggregate (sum/avg/count/min/max over a
   column), the answer is computed directly from the table's parsed
   `pandas.DataFrame` — the LLM is bypassed entirely for that answer. An
   LLM never gets a chance to "estimate" a number that a program can just
   read. (`backend/app/generate/table_answer.py`.)
4. **True cross-modal retrieval, benchmarked against a baseline.** Figures
   and diagrams are retrieved two different ways so the choice is measured,
   not assumed: a genuine cross-modal path (CLIP embeds the query text and
   the page image into the same space, no OCR involved) versus an
   OCR-caption baseline (the region's OCR'd text embedded into the same
   text index as everything else). Both are switchable per-query and
   compared head-to-head in `backend/eval/run_eval.py`.
5. **Pixel-level visual citations.** Every chunk (text, table cell, figure
   region) carries `(page_number, bbox)` provenance from ingestion onward.
   The frontend's citation viewer renders the actual cited page image with
   the bounding box overlaid, and colors claims green/red by whether NLI
   actually supported them — so "trust me" is replaced with "here's the
   exact region this came from." (`frontend/components/CitationViewer.tsx`,
   served by `GET /page/{session}/{page}`.)

## Architecture

Two independently deployed tiers, talking over HTTPS. The frontend never
calls the backend directly from the browser — it proxies through its own
Next.js route handlers so the shared `BACKEND_TOKEN` stays server-side; the
user's own LLM key (BYOK) is held in browser `sessionStorage` and forwarded
per-request, never persisted by either tier.

```mermaid
flowchart LR
    subgraph Browser
        UI["Next.js UI\nupload · chat · citation viewer · /eval dashboard"]
    end
    subgraph Vercel["Vercel (Next.js, frontend/)"]
        Proxy["API routes\n/api/ingest /api/documents /api/answer /api/page /api/eval-report\n(attaches BACKEND_TOKEN server-side)"]
    end
    subgraph Space["Google Cloud Run, free tier CPU (backend/)"]
        API["FastAPI\n/ingest /documents /answer /page /eval/report"]
        Ingest["Ingest\nPyMuPDF -> docTR OCR -> img2table -> chunker"]
        Index["Index\nFAISS text + FAISS image (CLIP) + BM25"]
        Retrieve["Retrieve\nhybrid RRF fusion, cross-modal, caption-baseline, reranker"]
        Verify["Verify\nNLI faithfulness gate + score-gated refusal"]
        Session["In-process session store\n(chunks + page images, per session id)"]
    end
    Provider["LLM provider (BYOK)\nOpenAI / Groq / Gemini / Anthropic"]

    UI <--> Proxy
    Proxy <--> API
    API --> Ingest --> Session
    Ingest --> Index
    API --> Retrieve --> Index
    Retrieve --> Verify
    Verify -- generation call, per-request key --> Provider
    Verify --> API
```

**Pipeline:** ingest → retrieve → verify → cite.

- **Ingest** (Phase 1): PyMuPDF renders pages + extracts native text where
  present; docTR OCR fills in scanned pages; img2table extracts table
  structure (with cell-level bbox); a chunker turns all of it into
  `text`/`table`/`figure` units, each carrying `(page, bbox)`. Multiple files
  can be ingested into **one combined, searchable session** and removed
  individually — removal rebuilds the index re-embed-only, never re-OCRing.
- **Retrieve** (Phases 2–3): bge-small text embeddings + BM25, fused by
  reciprocal-rank fusion, optionally reranked by a bge cross-encoder;
  figures retrieve either via CLIP cross-modal search or an OCR-caption
  text-index fallback, selectable per query.
- **Verify** (Phase 4): the NLI faithfulness gate and the score-gated
  refusal checks described above. Neither threshold is calibrated; both are
  measured in [`RESULTS.md`](RESULTS.md).
- **Cite**: every surviving claim points back at a `(page, bbox)`, served
  as an image crop-able region via `GET /page/{session}/{page}`.

### Why this split

- **No GPU anywhere, no paid infra** was a hard constraint — a free-tier
  Google Cloud Run instance runs every model (embeddings, CLIP, reranker,
  NLI) via `sentence-transformers` on CPU, and the frontend's own hosting
  (Vercel) is free-tier for a project this size. There's no hosted vector DB
  either — FAISS runs in-process in the Cloud Run instance's memory
  (in-process, per session).
- **BYOK, not a hosted API key**, keeps the whole project operable at zero
  ongoing cost to whoever runs it — ingestion/retrieval/verification are
  100% local and free; only the final generation call needs a provider key,
  and that key is the *user's own*, never the deployer's.
- **Headless backend** — FastAPI returns JSON only, no server-rendered UI —
  so the ML tier and the UI tier can be deployed, scaled, and iterated on
  independently.

## Tech stack

**Backend** — Python 3.12, FastAPI, PyMuPDF (page rendering + native text),
docTR (`python-doctr`, scanned-page OCR), img2table (table structure
detection, backed by the same docTR OCR), pandas (table math), `sentence-transformers`
for every transformer model in one library — `BAAI/bge-small-en-v1.5` (text
embeddings), `clip-ViT-B-32` (image embeddings), `BAAI/bge-reranker-base`
(cross-encoder reranking), `cross-encoder/nli-deberta-v3-base` (faithfulness
NLI) — `faiss-cpu` (vector search), `rank-bm25` (sparse retrieval), `httpx`
(BYOK provider calls). One embedding library was a deliberate choice to
minimize dependency surface and RAM footprint on a free 16GB CPU box.

**Frontend** — Next.js (App Router, TypeScript), shadcn/ui + Tailwind,
hand-rolled SVG charts for the `/eval` dashboard (see the `dataviz`
skill-driven implementation in `frontend/app/eval/page.tsx` — no charting
library dependency for four bar groups and a couple of progress bars).

**Providers (BYOK)** — OpenAI, Groq, Gemini (via its OpenAI-compatible
endpoint), Anthropic — routed through one adapter
(`backend/app/generate/providers.py`) that also handles attaching page
images to the last user turn for vision-capable models.

**Deploy** — Docker on Google Cloud Run (free tier) for the backend, Vercel
for the frontend. See [`DEPLOY.md`](DEPLOY.md).

## Local dev quickstart

### Backend

```bash
cd backend
python -m venv .venv && source .venv/Scripts/activate   # Windows Git Bash; use .venv/bin/activate on macOS/Linux
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
BACKEND_TOKEN=dev-secret uvicorn app.main:app --reload --port 7860
```

`GET http://localhost:7860/health` should return `{"status":"ok"}`. Run the
test suite with `pytest` from `backend/` (some tests download small models
on first run — see the `HF_HOME`/`TORCH_HOME` note in `BENCHMARK.md` if
you're on a long Windows path).

### Frontend

```bash
cd frontend
npm install
cp .env.example .env.local   # set BACKEND_URL=http://localhost:7860, BACKEND_TOKEN=dev-secret
npm run dev
```

Open `http://localhost:3000`, upload a document, paste a free
[Groq](https://console.groq.com/keys) or
[Gemini](https://aistudio.google.com/apikey) API key into the settings
panel (**BYOK** — held in your browser's `sessionStorage` only, forwarded
per-request, never written to disk on either tier), and ask a question.

### Deploying for real

See [`DEPLOY.md`](DEPLOY.md) for the full Google Cloud Run + Vercel
runbook (with your own accounts, no shared infra).

## Evaluation

`backend/eval/run_eval.py` is a reproducible benchmark: it ingests a fixed
DocVQA-derived corpus, runs a ~40-question gold set (including deliberately
out-of-corpus questions to score refusal) through all four retrieval modes,
and writes `backend/eval/report.json`, which the `/eval` dashboard
visualizes. Read that dashboard with three caveats, all established in
[`RESULTS.md`](RESULTS.md):

- its **"citation accuracy" is recall@1 under another name** — it is computed
  from `retrieved_pages[0]`, not from the citations the generated answer
  actually emits;
- its **"refusal accuracy" is the class prior**, because the gate refuses
  nothing at the shipped threshold;
- its **faithfulness fields are `null`** in the committed run and have never
  been populated, so no end-to-end faithfulness rate for this pipeline exists.
  The gate's quality is known only from the RAGTruth validation above, which
  is a different corpus.

What the harness genuinely measures head-to-head:

- **Cross-modal retrieval vs. the OCR-caption baseline** — does embedding
  the image directly with CLIP actually beat embedding its OCR'd caption
  text? (It does not, clearly.)
- **Hybrid (dense + BM25 fusion) vs. dense-only** retrieval — and, added in
  `RESULTS.md`, both against a BM25-only baseline, which is the comparison
  that matters and the one the margin fails to clear.

### Latest measured run

From [`RESULTS.md`](RESULTS.md) — 151 DocVQA-derived questions over a 40-page
corpus, with 95% bootstrap confidence intervals. The table reports the **107
questions** kept by an ambiguity filter; `RESULTS.md` reports every number on
all 151 as well, and the unfiltered figures are substantially lower.

| retrieval mode | R@1 [95% CI] | R@5 [95% CI] | MRR [95% CI] |
|---|---|---|---|
| **hybrid + rerank** (production default) | **0.832 [0.757, 0.897]** | 0.953 [0.907, 0.991] | 0.883 [0.829, 0.932] |
| dense + rerank | 0.813 [0.738, 0.888] | 0.944 [0.897, 0.981] | 0.864 [0.807, 0.918] |
| hybrid, no rerank | 0.813 [0.738, 0.879] | 0.935 [0.888, 0.972] | 0.856 [0.795, 0.912] |
| **BM25 only** (simple baseline) | 0.794 [0.720, 0.869] | 0.925 [0.869, 0.972] | 0.850 [0.787, 0.905] |
| dense, no rerank | 0.701 [0.607, 0.785] | 0.860 [0.794, 0.925] | 0.772 [0.700, 0.839] |
| caption_baseline (bge on page OCR) | 0.692 [0.598, 0.776] | 0.879 [0.813, 0.935] | 0.768 [0.698, 0.836] |
| cross_modal (CLIP text → page image) | 0.290 [0.206, 0.374] | 0.551 [0.458, 0.645] | 0.387 [0.307, 0.469] |

On all 151 questions, hybrid+rerank gets R@1 **0.623 [0.543, 0.702]**, BM25
0.603, caption_baseline 0.556 and CLIP 0.252. On the 44 ambiguous questions
alone, hybrid+rerank gets R@1 0.114.

Two honest readings of this table:

- **CLIP loses badly to text on text-dense scans** (R@1 0.290 vs 0.832) — worth
  knowing before reaching for a heavier vision model. This finding survives
  re-measurement.
- **The full pipeline's margin over plain BM25 does not clear its own error
  bars**: +0.037 [−0.028, 0.103] on the filtered set, +0.020 [−0.040, 0.079]
  on all 151. A single lexical baseline gets most of the way there, and the
  interval includes zero. That is reported here because it is true, not
  because it flatters the architecture.

An earlier version of this section showed a 38-question run from
`backend/eval/report.json` in which `caption_baseline` appeared *best* at
recall@5 0.80. That run was retrieval-only, had no confidence intervals, and
its ranking does not survive the larger evaluation — caption_baseline is
mid-table above. Its faithfulness columns were `null`, and the
`refusal acc` column was the never-refuse class prior, as explained above.

> **The `refusal acc` 0.789 in that artifact is retracted, not reproduced** —
> it is the class prior. See [Correction](#correction).

## Skills demonstrated

- **LLM application development, RAG, agentic systems** — a full multimodal
  retrieval-augmented generation pipeline with mode-switchable retrieval
  architectures and a BYOK multi-provider adapter.
- **Production ML deployment / MLOps** — four CPU-only transformer models
  plus an OCR pipeline served from a headless FastAPI backend, containerized
  and deployed to a real (free-tier) host with baked-in model weights for a
  warm cold start.
- **System design & architecture** — a documented, deliberate split between
  a stateless UI/proxy tier and a stateful ML tier, with explicit tradeoffs
  recorded inline (`# ponytail:` comments throughout the backend) for
  scope decisions like in-memory session storage.
- **RESTful API design** — a small, typed FastAPI surface (`/health`,
  `/ingest`, `POST`/`DELETE /documents` for multi-file sessions, `/answer`,
  `/page/{session}/{page}`, `/eval/report`) with a shared bearer-token auth
  dependency.
- **Test-driven development** — the backend was built test-first per module
  (`backend/tests/`, 26 test files / 120 passing tests mirroring `app/`'s
  structure); the TDD task breakdown this was built
  from.
- **Containerization & Docker** — a from-scratch `backend/Dockerfile` tuned
  for a memory/disk-constrained free host (CPU-only torch pinned before
  `requirements.txt`, models baked at build time, non-root user).
- **Data engineering** — a streaming HuggingFace `datasets` fetch
  (`backend/scripts/fetch_sample_docs.py`) that bounds its own download
  size instead of materializing a multi-GB split.

## Project structure

```
Multimodal-RAG/
├── DEPLOY.md                 # Google Cloud Run + Vercel deploy runbook
├── BENCHMARK.md              # how to generate real eval numbers
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI app, routes, token auth
│   │   ├── ingest/           # PyMuPDF loader, docTR OCR, img2table, chunker
│   │   ├── index/            # bge/CLIP embedders, FAISS + BM25 store, reranker
│   │   ├── retrieve/         # hybrid fusion, cross-modal, caption-baseline routing
│   │   ├── verify/           # NLI claim splitting + faithfulness gate
│   │   ├── generate/         # BYOK provider adapter, answer orchestration, table math
│   │   └── session.py        # in-process per-session doc/index store
│   ├── eval/                 # gold set, metrics, run_eval.py benchmark runner
│   ├── scripts/               # fetch_sample_docs.py (DocVQA corpus fetch)
│   ├── tests/                 # pytest, mirrors app/
│   ├── Dockerfile
│   └── README.md              # Hugging Face Space card (optional alt. deploy)
└── frontend/
    ├── app/
    │   ├── page.tsx           # upload + chat + visual citation viewer
    │   ├── eval/page.tsx      # benchmark dashboard
    │   └── api/                # proxy route handlers (attach BACKEND_TOKEN server-side)
    ├── components/             # shadcn/ui + CitationViewer, KeyForm, etc.
    └── lib/backend.ts          # typed backend client
```

## Testing

Backend: `pytest` from `backend/` — **120 passing tests** across 26 files
under `backend/tests/` covering ingestion, multi-file sessions, indexing,
retrieval, verification, table math, provider routing, and the eval runner
itself, TDD'd module-by-module. Some tests download small
models on first run (see `BENCHMARK.md`'s cache-path note). Frontend:
`npm test` runs the Node-native test runner over `lib/**/*.test.mts`
(bbox-scaling math for the citation overlay).

## Roadmap / known limitations

- Sessions are in-process and in-memory (`backend/app/session.py`). Because
  the store is in-process, the backend is pinned to a **single Cloud Run
  instance** (`--max-instances=1`) so an ingest and its follow-up answer
  always hit the same process — the correct fix for a demo, but it means no
  horizontal scaling. A redeploy or scale-to-zero cold start still drops
  ingested documents (no persistent store, by design — see the file's
  `ponytail:` comment). Moving the store to shared/persistent storage is the
  prerequisite for lifting the single-instance cap.
- `img2table` runs its own OCR pass independent of the page-level docTR
  OCR, so a scanned page containing a table gets OCR'd twice — a real,
  known inefficiency (see `BENCHMARK.md`), not yet addressed since it
  doesn't affect answer quality, only ingestion latency.
- Table-aggregate detection is keyword + column-name matched, not a general
  NL-to-pandas translator — sufficient for "what's the total of the Amount
  column"-style questions, not arbitrary table reasoning.
- No persistent vector DB or multi-replica scaling — intentionally out of
  scope for a free-tier, scale-to-zero Cloud Run deployment (see Global
  Constraints are documented beside the code they govern).

## License

[MIT](LICENSE) © Shivani Bokka. Free to use, modify, and distribute with
attribution — see the [`LICENSE`](LICENSE) file for the full text.
