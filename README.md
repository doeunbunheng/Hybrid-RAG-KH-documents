# Khmer education policy RAG project

Start with [README.md](README.md) for installation and [app.py](app.py) for the Streamlit demo. To review a question, find its passage file in the [dataset table](#which-passages-go-with-each-question-file).

## System architecture

The [architecture overview](README.md#architecture) shows the running services. The diagrams below trace the data from a source PDF to a cited answer and show how evaluation uses the same Python modules.

### Runtime components

| Component | Interface | Responsibility |
|---|---|---|
| Browser | Streamlit page | Submit a Khmer question, choose a search method and inspect citations. |
| [Streamlit](app.py) | Python function `ask()` | Load the reviewed corpus, call the ranker, expand selected headings and display the response. |
| [Retrieval](src/retrieve.py) | `rank()` and `select_context()` | Return ranked passages and choose answer context, resolving requested numbered reforms. |
| [Answer generation](src/answer.py) | `generate()` | Return answer text and cited passage records, or the Khmer abstention message and an empty list. |
| [Evaluation dashboard](evaluation/dashboard.py) | Streamlit tabs | Read saved reports and display aggregate charts and per-question evidence, answers and citations. |
| Ollama | Local HTTP on `127.0.0.1:11434` | Serve BGE-M3, Gemma and Qwen locally. |
| Local files | JSONL, NumPy and JSON | Store reviewed evidence, reusable embeddings and evaluation reports. |

The Python modules run in the Streamlit process. The demo requires no FastAPI server or external database. Milvus and PostgreSQL are proposed extensions. The command-line `bge` backend can also load BGE-M3 through Sentence Transformers. The demo uses `bge-ollama` for vector search. The comparison runner additionally supports local BGE reranking.

### 1. Document preparation

```mermaid
flowchart LR
    Sources["data/sources.json"] --> PDF["Source PDF"]
    PDF --> Text["Extract embedded text<br/>prepare.py"]
    PDF --> OCR["Render pages and run Khmer OCR<br/>ocr.py"]
    Text --> Review["Check text against page images"]
    OCR --> Review
    OCR --> Compare["Check pilot headings<br/>check_ocr.py"]
    Compare --> Review
    Review --> Corpus["Reviewed passages<br/>data/pilot/"]
    Review --> Details["Page 12 descriptions"]
```

Reviewers check Khmer characters, numbers and reading order against the page image. They retain the document ID, one-based PDF page, passage ID and source URL with the reviewed text. The app reads these records directly, so it does not run OCR for each question.

### 2. Retrieval and passage selection

```mermaid
flowchart TD
    Input["Khmer question + 17 reviewed passages"] --> Mode{"Search method"}
    Mode -->|Lexical or hybrid| L["Count character trigrams<br/>and compute cosine similarity"]
    Mode -->|BGE-M3 or hybrid| V["Embed question and load passage vectors<br/>then compute cosine similarity"]
    L -->|Lexical only| Top["Select up to two passages<br/>Resolve requested numbered reforms"]
    V -->|Vector only| Top
    L -->|Hybrid| F["Normalize each score list<br/>and average with equal weights"]
    V -->|Hybrid| F
    F --> Top
    Top --> Context["Expand page 12 headings when available"]
```

**Lexical search** counts overlapping sequences of three characters in normalized text. It can rank passages without calling Ollama.

**Vector search** reads the BGE-M3 model digest from `GET /api/tags`. The digest and ordered passage texts determine the cache filename under `data/processed/bge-m3/`. On a cache miss, `POST /api/embed` creates 1,024-dimensional passage vectors in batches of up to eight. Each request embeds the new question. The dot product of unit-length vectors gives cosine similarity.

**Hybrid search** joins both rankings by passage ID. For each question it rescales lexical and vector scores separately using min–max normalization. Each contributes 50% of the final score. Equal totals favor the higher lexical score, then the higher vector score.

### 3. Answer generation and validation

```mermaid
flowchart TD
    Input["Question and selected evidence"] --> Filter{"Evidence remains after<br/>currency and year checks?"}
    Filter -->|No| Stop["Return Khmer abstention<br/>and no citations"]
    Filter -->|Yes| Direct{"Unique validated headcount<br/>or percentage sentence?"}
    Direct -->|Yes| Return["Return answer and cited passages"]
    Direct -->|No| Model["Gemma or Qwen selects a sentence ID<br/>POST /api/generate"]
    Model --> Parse{"Valid selection for every required source?"}
    Parse -->|Yes| Copy["Copy source text and check numeric evidence"]
    Parse -->|No| Stop
    Copy -->|Valid| Return
    Copy -->|Invalid| Stop
```

The selector receives numbered Khmer sentences after compatibility checks. It returns a sentence number or zero to decline. The application resolves citations itself. For comparisons, each source supplies one numbered quote. If a required reform is missing, the system declines. The [paired model comparison](evaluation/answer_comparison.py) uses frozen method rankings and the same `select_context()` helper, while the live demo applies it to live rankings. The earlier free-form Qwen pipeline remains available in `generate_baseline()` for the original benchmark.

### 4. Evaluation outside the demo

```mermaid
flowchart LR
    Data["Reviewed passages<br/>and labeled questions"] --> R["retrieval.py<br/>Compare search methods"]
    Data --> A["run.py<br/>Rank and generate answers"]
    R --> Metrics["Hit@1, Hit@5<br/>MRR and nDCG@5"]
    A --> Checks["Citation, numeric coverage<br/>and abstention checks"]
    Metrics --> Reports[("evaluation/results/<br/>JSON reports")]
    Checks --> Reports
    Reports --> Dashboard["dashboard.py<br/>Charts, tables and question review"]
```

The [retrieval benchmark](evaluation/retrieval.py) searches 24 pooled passages and scores 26 answerable questions. It also reports ranks restricted to each original subset. The [answer evaluator](evaluation/run.py) accepts selected passage and question files and can score the two unsupported questions. The demo searches 17 passages. The dashboard reads the saved reports and does not call Ollama.

**Example trace.** For `pilot-001`, the user asks “តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?” The expected result is the reform 5 heading on PDF page 12. Streamlit uses its passage ID to look up the full description, then sends that evidence to the answer module. The citation should support the answer “ការងារអធិការកិច្ច” (inspection work).

## Repository layout

The tree groups older reports by filename pattern. Local downloads, OCR output, and caches are listed separately below.

```text
project/
├── README.md                              Setup, demo, experiments and results
├── PROJECT_STRUCTURE.md                   File map and dataset relationships
├── Group01_proposal.pdf                   Original project proposal
├── requirements.txt                       Python dependencies
├── .gitignore                             Local files excluded from Git
├── app.py                                 Streamlit question and answer interface
├── data/
│   ├── sources.json                       Document IDs, titles and source URLs
│   └── pilot/
│       ├── passages.jsonl                 Four page 12 reform headings
│       ├── reviewed-page-12-passages.jsonl  Full descriptions for retrieved headings
│       ├── reviewed-ocr-passages.jsonl    Reviewed OCR excerpts from pages 7–42
│       ├── heldout-ocr-passages.jsonl     Reviewed excerpts from pages 44–60
│       └── teacher-plan-reviewed-passages.jsonl  Reviewed teacher-plan excerpts (pages 6–11, 53–55)
├── src/
│   ├── prepare.py                         Extract text and retain source page numbers
│   ├── ocr.py                             Render pages and recognize Khmer text
│   ├── check_ocr.py                       Compare OCR and PDF text with verified headings
│   ├── retrieve.py                        Rank passages by lexical, vector, hybrid or reranked search
│   ├── rerank.py                          Download and run the local BGE cross-encoder
│   └── answer.py                          Generate Khmer answers and validate citations
└── evaluation/
    ├── questions.jsonl                    Original reform questions
    ├── ocr-questions.jsonl                Questions about reviewed OCR excerpts
    ├── heldout-questions.jsonl            Additional regression questions
    ├── comparison-questions.jsonl         Fifty fresh comparison questions
    ├── teacher-plan-questions.jsonl       Twenty independent teacher-plan questions
    ├── retrieval.py                       Compare rankings without generating answers
    ├── run.py                             Evaluate answers, citations and abstentions
    ├── compare.py                         Run the final retrieval and answer comparison
    ├── answer_comparison.py               Replay frozen rankings with extractive answers
    ├── teacher_plan_comparison.py         Evaluate the independent teacher-plan split
    ├── dashboard.py                       Saved-results Streamlit evaluation dashboard
    ├── validate_dataset.py                Validate frozen and teacher-plan labels and evidence
    ├── test_grounding.py                  Numeric and evidence validation tests
    ├── test_retrieval.py                  Ranking, scoring and embedding cache tests
    ├── test_comparison.py                 Comparison metrics and reranker tests
    ├── test_teacher_plan.py               Independent split and saved-report tests
    ├── test_dashboard.py                  Dashboard load and question-review smoke test
    └── results/
        ├── pilot.json                     Original pilot report
        ├── combined-*.json                Combined pilot runs
        ├── heldout-*.json                 Held-out runs
        ├── retrieval-bge-ollama.json      Lexical, BGE-M3 and hybrid rankings
        ├── final-comparison.json          Fifty-question rankings and generated answers
        ├── teacher-plan-fresh.json        Independent teacher-plan retrieval and answer results
        └── comparison-review.csv          Question-by-question answer review
```

## Which passages go with each question file?

| Questions | Searchable passages | Answerable | Unsupported |
|---|---|---:|---:|
| [questions.jsonl](evaluation/questions.jsonl) | [passages.jsonl](data/pilot/passages.jsonl) · 4 | 4 | 1 |
| [ocr-questions.jsonl](evaluation/ocr-questions.jsonl) | [reviewed-ocr-passages.jsonl](data/pilot/reviewed-ocr-passages.jsonl) · 13 | 13 | 0 |
| [heldout-questions.jsonl](evaluation/heldout-questions.jsonl) | [heldout-ocr-passages.jsonl](data/pilot/heldout-ocr-passages.jsonl) · 7 | 9 | 1 |
| **Pooled evaluation** | **24 passages** | **26** | **2** |
| [comparison-questions.jsonl](evaluation/comparison-questions.jsonl) | **Pooled 24 passages** | **40** | **10** |
| [teacher-plan-questions.jsonl](evaluation/teacher-plan-questions.jsonl) | [teacher-plan-reviewed-passages.jsonl](data/pilot/teacher-plan-reviewed-passages.jsonl) · 16 | 17 | 3 |

The demo searches the first two passage files together. When it retrieves a page 12 heading, it looks up the full description in [reviewed-page-12-passages.jsonl](data/pilot/reviewed-page-12-passages.jsonl) using `parent_passage_id`. Those eight descriptions provide context after retrieval and are excluded from the 24 searchable passages.

For example, to check `pilot-001`, open the first question file and find its `supporting_excerpt` in the first passage file. The retrieval scorer checks the document ID, PDF page and excerpt together. The [retrieval report](evaluation/results/retrieval-bge-ollama.json) records the rank and top five candidates for each answerable question. Use [answer evaluation](evaluation/run.py) to check whether the system declines unsupported questions.

## Local files excluded from Git

| Path | Purpose |
|---|---|
| `.venv/` | Project Python environment |
| `data/pdfs/` | Downloaded source documents, including `education-strategic-plan.pdf` |
| `data/processed/*.jsonl` | Generated passages with page references |
| `data/processed/ocr-*/` | Page images, OCR text and review batches |
| `data/processed/bge-m3/` | Cached passage embeddings for the local Ollama model |
| `data/processed/bge-reranker/` | Verified tokenizer and quantized ONNX reranker weights |
| `__pycache__/` | Python bytecode caches |

The reviewed JSONL files are committed, so the demo can run without repeating OCR. When extending the corpus, compare the OCR text with the page image before adding a reviewed excerpt to `data/pilot/`. Keep each JSONL record on one UTF-8 line.

## Comparative evaluation

The [50-question benchmark](evaluation/comparison-questions.jsonl) uses the same 24 passages with separate labels. Each row stores an array of zero, one or two evidence records. Use [validate_dataset.py](evaluation/validate_dataset.py) to check IDs, category counts, page numbers and excerpts. The original pilot and regression question files remain unchanged.

```mermaid
flowchart LR
    Q["50 questions"] --> Rank["Lexical, vector and hybrid search"]
    Rank -->|Hybrid top five| BGE["BGE cross-encoder on CPU"]
    Rank -->|Original rankings| Scoring["Retrieval scoring"]
    BGE -->|Reordered candidates| Scoring
    Scoring -->|Top two per method| RAG["Grounded answer pipeline"]
    Q --> Base["Qwen without passages"]
    Base --> Report[("Comparison report")]
    RAG --> Report
```

[rerank.py](src/rerank.py) installs and verifies the tokenizer and ONNX model under `data/processed/bge-reranker/`. [compare.py](evaluation/compare.py) runs the comparison. [test_comparison.py](evaluation/test_comparison.py) covers multi-passage metrics, shortlist ordering, citation completeness and abstention punctuation. See [setup and scoring](README.md#fifty-question-comparison).

Save each new report under a distinct name in [evaluation/results/](evaluation/results/) to preserve the earlier runs.

The independent teacher-plan split adds 16 passages and 20 questions (6 factual, 3 paraphrased, 6 numerical, 2 multi-evidence, 3 unsupported) from the Teacher Policy Action Plan 2024–2030, pages 6–11 and 53–55. [validate_dataset.py](evaluation/validate_dataset.py) checks it through `teacher_plan_dataset()` for schema, counts, exact excerpts, echo-free reference answers, and disjoint IDs/texts from the frozen split. [teacher_plan_comparison.py](evaluation/teacher_plan_comparison.py) writes [teacher-plan-fresh.json](evaluation/results/teacher-plan-fresh.json) with retrieval and answer metrics plus raw outputs; [test_teacher_plan.py](evaluation/test_teacher_plan.py) verifies the split and saved-report fingerprints without calling Ollama. The frozen files and earlier reports are not modified.

## Saved results dashboard

[evaluation/dashboard.py](evaluation/dashboard.py) is a Streamlit app for inspecting the saved comparison reports. It reads `final-comparison.json`, `extract-hybrid-qwen2.5-3b.json`, and `extract-hybrid-gemma4-e2b.json`, validates the pooled dataset through `validate_dataset.dataset()`, and never calls Ollama or reruns retrieval.

```powershell
.\.venv\Scripts\python.exe -m streamlit run evaluation/dashboard.py
```

The **Retrieval comparison** tab charts Hit@1, MRR, nDCG@5, all-evidence coverage and question-type counts. The **Answer pipelines** tab compares citation, refusal, numeric coverage, character F1 and latency metrics. The **Question review** tab shows per-method ranks for the labeled evidence, expected excerpts, and each saved answer with expandable cited passages. Original generation outputs align with the question split by position because they do not carry a `question_id` field. Charts use Streamlit's built-in Vega-Lite support, requiring no additional plotting package. [test_dashboard.py](evaluation/test_dashboard.py) smoke-tests page loading, a multi-evidence question, and an unsupported question.
