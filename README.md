# Khmer Question Answering for Cambodian Education Policy

Group 01 · Advanced Programming for Data Science

The project answers Khmer questions about Cambodian education policies and strategic plans. Each answer should cite the document and PDF page that support it. When the retrieved passages provide insufficient evidence, the system should say so in Khmer.

See the [project proposal](Group01_proposal.pdf) for the full scope. The repository includes reviewed Khmer passages and questions, so you can try the demo without downloading PDFs or running OCR.

## Quick start

1. [Set up Python](#1-set-up-python) and start Ollama.
2. From the project root in PowerShell, download the answer and embedding models once, then launch the demo.

   ```powershell
   ollama pull gemma4:e2b
   ollama pull bge-m3
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

3. Try **តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?** with **Lexical** selected. Open the citation and check that it points to PDF page 12.
4. Select **BGE-M3** or **Hybrid** in the sidebar and submit the same question again. Compare the cited passages. For results across all labeled questions, see the [retrieval comparison](#local-bge-m3-retrieval).
5. To inspect the saved retrieval and answer comparisons without Ollama, run `.\.venv\Scripts\python.exe -m streamlit run evaluation/dashboard.py`.

## Current progress

| Work | Status |
| --- | --- |
| Source collection | Downloaded and opened the Ministry's 245-page Khmer Education Strategic Plan, second edition. The source list also includes two Khmer action plans for expanding the dataset. |
| PDF extraction | Ran `src/prepare.py` and generated 3,886 candidate passages with document and page metadata. Sampled text contains incorrect Khmer characters, so the full extraction needs verified OCR or a better text layer before indexing. |
| Khmer OCR | Tested PDF page 12 against four verified headings. Automatic full-page OCR matched three exactly and dropped reforms 6–8. The single-block layout recovered all three with minor errors, and it also completed truncated prose on pages 7, 11, and 13. A 50-page block-layout sample (PDF pages 1–50) produced 50 records with mean confidence 76.1; page 6 is blank, page 1 is the cover, and table/chart pages remain noisy. The output still needs review before indexing. See the [Khmer OCR check](#khmer-ocr-check) for commands and output paths. |
| Pilot dataset | Transcribed four headings from PDF page 12 and verified the evidence links for four answerable questions. A fifth question asks for information outside the documents and tests abstention. All eight full page-12 descriptions (reforms 5–12) were also transcribed and checked against the page image for the demo. |
| Reviewed OCR batch | Added eight checked excerpts from pages 18, 20, 31, 40, and 42, bringing the reviewed OCR set to 13 passages and 13 questions. Lexical retrieval ranked the reference evidence first for all 13 (Hit@1 13/13, MRR 1.000). |
| Retrieval | [Local BGE-M3, lexical, and hybrid retrieval](#local-bge-m3-retrieval) all ranked the labeled passage first on each original set. Across the pooled corpus, lexical search and hybrid fusion scored 26/26; BGE-M3 scored 25/26 at rank one. |
| Answer generation | [Evidence selection](#khmer-evidence-selection) uses Gemma by default. It returns source sentences with citations or declines when evidence is insufficient. Heading-aware context resolves explicitly named numbered reforms from the full ranking; the hybrid replay cites all required sources on 40/40 answerable questions. |
| Demo | Implemented `app.py` with a Khmer question form, selectable lexical, BGE-M3, or hybrid retrieval over 17 reviewed passages (four page-12 headings and 13 OCR excerpts), expansion to the full reviewed page-12 descriptions before generation, Gemma or Qwen sentence selection, expandable citations with PDF links, and a Khmer insufficient-evidence message. |
| Evaluation dashboard | Added `evaluation/dashboard.py`, a Streamlit dashboard that reads the saved reports for retrieval charts, answer-pipeline tables, evidence ranks, citations, and Khmer answer review without rerunning models. |
| Final comparison | Added 50 fresh questions (40 answerable, 10 unsupported), a dataset validator, a local BGE reranker, and a comparison runner. Retrieval ranked at least one required passage first on 37–39 of 40 questions. In a provisional answer review, hybrid search met the reference on 18/40 answerable questions; reranking did not improve the end-to-end result. See [comparison results](#comparison-results). |
| Independent fresh-document evaluation | Added 16 reviewed passages and 20 questions from the Teacher Policy Action Plan 2024–2030 (reviewed pages 6–11 and 53–55), separate from the frozen split. Reranked retrieval placed all required passages in the top two. Grounded Gemma cited all required passages on 13/17 answerable questions, declined 3/3 unsupported questions, and had two false refusals. See [independent teacher-plan evaluation](#independent-teacher-plan-evaluation). |

The demo uses the reviewed pilot from selected pages 7–42. A separate [held-out evaluation](#held-out-evaluation) covers six pages beyond page 42. After two grounding fixes, the system cited the expected passage for all nine answerable questions and declined the unsupported question.

## Work completed step by step

1. **Collected the source document.** Downloaded the Ministry's 245-page Khmer Education Strategic Plan 2024–2028, second edition, and recorded its source link in `data/sources.json`.
2. **Extracted candidate passages.** Ran `src/prepare.py` and generated 3,886 candidates with document and page metadata. Sampling showed incorrect Khmer characters in the embedded text, so the output was kept for diagnostics rather than indexed directly.
3. **Tested Khmer OCR on page 12.** Rendered the page at 300 DPI, ran Tesseract Khmer OCR, and compared the output with four verified headings. Automatic layout matched three headings and dropped reforms 6–8; a targeted crop with `tessdata_best` recovered reform 8, and a later single-block run recovered reforms 6–8 together. The raw text still needed review.
4. **Sampled more OCR pages.** Ran `src/ocr.py` on PDF pages 7, 11, 13, and 25, saving page images, raw Khmer text, and an unreviewed JSONL report in `data/processed/ocr-review/`.
5. **Reviewed OCR excerpts.** Corrected three excerpts from pages 11 and 13 and saved them in `data/pilot/reviewed-ocr-passages.jsonl` for retrieval and evaluation.
6. **Built the pilot corpus.** Transcribed four concise headings from page 12 into `data/pilot/passages.jsonl` and wrote five pilot questions with reference answers, PDF pages, and supporting excerpts in `evaluation/questions.jsonl`.
7. **Implemented retrieval.** Tested BGE-M3 via Ollama and character trigrams on the same questions and passages. See the [retrieval report](evaluation/results/retrieval-bge-ollama.json).
8. **Implemented answer generation.** Added `src/answer.py` with local Qwen via Ollama. The first five-question run produced two correct answers, two wrong answers with correct citations, and one correct abstention.
9. **Built the demo.** Added `app.py` with a Khmer question form, lexical retrieval, Qwen generation, expandable citations with PDF links, and a Khmer insufficient-evidence message.
10. **Ran the combined pilot.** Combined seven reviewed passages and eight questions. Lexical retrieval ranked the reference evidence first for all seven answerable questions. The one-passage run was better than the three-passage run, but the model still returned fragments or repeated the question.
11. **Transcribed full page-12 descriptions.** Checked the four full reform descriptions against the page image and saved them in `data/pilot/reviewed-page-12-passages.jsonl` with parent passage IDs.
12. **Fixed the answer-quality problem.** Changed the prompt to request one complete Khmer sentence and an `answerable` flag; added validation for empty, non-Khmer, echoed, and unknown-citation answers; increased the output limit; and expanded page-12 headings to full reviewed descriptions before generation.
13. **Reran the evaluation.** The expanded page-12 run produced a complete sentence or correct abstention for every question: Hit@1 7/7, reference evidence cited 7/7, correct abstention 1/1. Exact match was 0/7 because answers are now full sentences; a manual spot-check found the reference fact or entity in all seven answerable answers.
14. **Updated the documentation.** Recorded the progress, problem and solution, commands, and results in this README.
15. **Recovered the missing reforms with block layout.** Reran pages 7, 11, 12, 13, and 25 with `--layout block` into `data/processed/ocr-review-block/`. Page 12 now contains reforms 6–8, and pages 7, 11, and 13 regained previously truncated sentences. Added the newly recovered reform 6 and 7 descriptions plus verified reform 9 and 12 descriptions to `reviewed-page-12-passages.jsonl`, bringing it to eight full descriptions.
16. **Added page-7 and page-11 excerpts.** Checked the block-layout text against the page images, added the teacher-redeployment and economic-context excerpts to `reviewed-ocr-passages.jsonl`, added two matching Khmer questions, and reran the lexical check (Hit@1 5/5, MRR 1.000).
17. **Ran a 50-page OCR sample.** Ran block layout on PDF pages 1–50 into `data/processed/ocr-review-block-50/`. The run produced 50 records with mean confidence 76.1 (range 0–88). Page 6 is blank, page 1 is the cover, and table/chart pages such as 25 and 50 still interleave columns and values.
18. **Reviewed a focused prose batch.** Checked pages 18, 20, 31, 40, and 42 against the page renders and added eight excerpts plus eight matching questions. The reviewed OCR set now has 13 passages and 13 questions; lexical retrieval ranked the reference evidence first for all 13 (Hit@1 13/13, MRR 1.000).
19. **Reran the combined pilot.** The set now has 17 passages and 18 questions (17 answerable plus the out-of-scope pilot question). Lexical retrieval ranked the reference evidence first for all 17 answerable questions. The first Qwen run cited the reference evidence on 15/17 and declined the out-of-scope question, but it incorrectly declined `ocr-009` and `ocr-011`, omitted the starting rate in `ocr-006`, and wrote 6,283 instead of 6,253 in `ocr-010`.
20. **Fixed numeric grounding and false abstentions.** Added Khmer/Arabic number normalization and exact-number validation, a targeted retry for missing or unsupported numbers, and an exact-sentence extractive fallback in `src/answer.py`. The rerun cited the reference evidence for all 17 answerable questions (17/17), correctly declined the out-of-scope question (1/1), and returned the source's 6,253 for `ocr-010`. Exact wording match remained 0/17 because the answers are full sentences.
21. **Evaluated a fresh comparison set with reranking.** Added `evaluation/comparison-questions.jsonl`, `evaluation/validate_dataset.py`, `evaluation/compare.py`, `src/rerank.py`, and local tests. The 50-question run compares lexical, BGE-M3, hybrid, and hybrid + BGE reranker retrieval with Qwen answers. See [comparison results](#comparison-results) for metrics and failure cases.
22. **Selected multi-evidence context before answering.** Added `select_context()` in `src/retrieve.py` to resolve explicitly named numbered reform headings from the full ranking without changing raw retrieval metrics. The demo, evaluation runner, and frozen-ranking answer comparison use it. Hybrid Gemma replay then cited all required sources for 40/40 answerable questions, falsely refused 0/40, and correctly refused 10/10 unsupported questions; held-out and combined extractive checks kept all expected citations.
23. **Added the evaluation dashboard.** Added `evaluation/dashboard.py` and `evaluation/test_dashboard.py`. The dashboard visualizes the saved retrieval comparison, answer-pipeline scores, question-type counts, and per-question expected evidence ranks and answers. Its review tab covers multi-evidence, answerable, and unsupported cases.
24. **Ran an independent fresh-document evaluation.** Reviewed the Teacher Policy Action Plan 2024–2030 against page images and added `data/pilot/teacher-plan-reviewed-passages.jsonl` (16 passages), `evaluation/teacher-plan-questions.jsonl` (20 questions: 6 factual, 3 paraphrased, 6 numerical, 2 multi-evidence, 3 unsupported), `evaluation/teacher_plan_comparison.py`, and `evaluation/test_teacher_plan.py`. Fresh results are stored only in `evaluation/results/teacher-plan-fresh.json`; the frozen split and earlier reports were not changed.

## Build flow

The 50-page OCR sample, combined pilot, demo, frozen 50-question comparison, and fresh-document teacher-plan evaluation are complete. Numeric answers use validation, a targeted retry, and an extractive fallback. The [50-question comparison](#fifty-question-comparison) adds fresh questions and local BGE reranking; the [independent teacher-plan evaluation](#independent-teacher-plan-evaluation) tests transfer to another document.

1. [Set up Python and download a source PDF](#1-set-up-python). Start with the Education Strategic Plan so you can repeat the existing pilot.
2. [Verify Khmer OCR on selected pages](#ocr-selected-pages). Compare the text with the page image and correct Khmer characters, numbers, and reading order before using an excerpt.
3. [Prepare reviewed passages for retrieval](#reviewed-passages-and-retrieval-check). Split corrected text at paragraph or section boundaries and save one passage per JSONL line. Include a unique passage ID, document ID and title, source URL, one-based PDF page number, and passage text. Add questions with verified supporting excerpts for the new passages.
4. [Test retrieval and answer generation](#5-build-vector-search-and-generate-the-first-answer). Start with the lexical backend and check that the expected evidence ranks first on the small pilot. Run the Qwen pilot and check each Khmer answer against its cited excerpt. Include a question that should receive an insufficient-evidence response.
5. [Add hybrid retrieval](#6-add-hybrid-retrieval) and [evaluate the configurations](#7-run-the-final-evaluation). Use the same held-out questions to compare vector search, hybrid search, and reranking. Review answer accuracy and citation accuracy separately.
6. [Run the demo](#8-run-the-demo). Connect the question form to retrieval and answer generation, then check that a reviewer can open the cited PDF and locate the evidence.

## Architecture

The browser connects to Streamlit. The app calls Python modules directly and uses a local Ollama server for embeddings and answer generation. The arrows show which components each part of the demo uses.

```mermaid
flowchart LR
    Web["Browser<br/>Khmer question"] <--> UI["Streamlit<br/>app.py"]
    UI --> Search["Search and ranking<br/>retrieve.py"]
    UI --> Answer["Answer and citations<br/>answer.py"]
    UI --> Files[("Reviewed passages<br/>JSONL")]
    Search --> Cache[("Passage vectors<br/>NumPy files")]
    subgraph Local["Ollama · 127.0.0.1:11434"]
        Embed["BGE-M3<br/>Embeddings"]
        Generate["Gemma 4 E2B or Qwen 2.5 3B<br/>Sentence selection"]
    end
    Search -->|Vector or hybrid| Embed
    Answer -->|When generation is needed| Generate
```

Streamlit passes up to two passages to the answer module. It resolves explicitly named numbered reform headings across the ranked list and, for a page 12 heading, loads the full reviewed description first. The browser displays a Khmer answer with its source or an insufficient-evidence message. A separate dashboard reads saved evaluation reports and charts them without calling Ollama.

See the [detailed architecture](PROJECT_STRUCTURE.md#system-architecture) for the OCR pipeline, search algorithms, model calls, validation and evaluation.

## Project structure

The [file map](PROJECT_STRUCTURE.md#repository-layout) covers source files, datasets and evaluation outputs.

```text
project/
├── README.md
├── PROJECT_STRUCTURE.md                    # Architecture and file map
├── Group01_proposal.pdf
├── requirements.txt                        # Pinned Python dependencies
├── data/
│   ├── sources.json                        # Document IDs, titles, and source links
│   ├── pdfs/                               # Downloaded Khmer policy PDFs
│   ├── pilot/
│   │   ├── passages.jsonl                   # Four manually transcribed headings
│   │   ├── reviewed-ocr-passages.jsonl      # 13 reviewed excerpts from pages 7–42
│   │   ├── heldout-ocr-passages.jsonl       # Seven excerpts from pages 44–60
│   │   ├── reviewed-page-12-passages.jsonl  # Eight full page-12 reform descriptions
│   │   └── teacher-plan-reviewed-passages.jsonl  # 16 excerpts from the teacher plan
│   └── processed/
│       ├── bge-m3/                         # Local embedding cache, excluded from Git
│       ├── bge-reranker/                   # Verified ONNX reranker, excluded from Git
│       ├── education-strategic-plan.jsonl   # Generated pilot passages
│       ├── ocr-review-block/                # Five-page block OCR sample
│       ├── ocr-review-block-50/             # Fifty-page block OCR sample
│       └── passages.jsonl                  # Generated passages from all sources
├── src/
│   ├── prepare.py                          # Extract passages and record PDF pages
│   ├── retrieve.py                         # Lexical, BGE-M3, hybrid, and reranked retrieval
│   ├── rerank.py                           # Download and run the local BGE cross-encoder
│   └── answer.py                           # Generate Khmer answers and resolve citations
├── evaluation/
│   ├── questions.jsonl                     # Pilot questions, reference answers, and evidence
│   ├── ocr-questions.jsonl                 # 13 questions for the reviewed OCR passages
│   ├── heldout-questions.jsonl             # Nine answerable questions and one unsupported case
│   ├── comparison-questions.jsonl           # 50 fresh questions for the final comparison
│   ├── teacher-plan-questions.jsonl         # 20 questions for the independent teacher-plan split
│   ├── retrieval.py                        # Compare retrieval without generating answers
│   ├── compare.py                          # Run retrieval and answer comparisons
│   ├── answer_comparison.py                # Replay frozen rankings with extractive answers
│   ├── teacher_plan_comparison.py          # Evaluate the independent teacher-plan split
│   ├── dashboard.py                        # Saved-results evaluation dashboard
│   ├── validate_dataset.py                 # Validate frozen and teacher-plan splits
│   ├── test_retrieval.py                   # Ranking, scoring and vector cache tests
│   ├── test_grounding.py                   # Numeric evidence and abstention tests
│   ├── test_comparison.py                  # Comparison metrics and reranker tests
│   ├── test_teacher_plan.py                # Independent split and saved-report tests
│   ├── test_dashboard.py                   # Dashboard load and question-review smoke test
│   ├── run.py                              # Compare retrieval and answer configurations
│   └── results/                             # Metrics and reviewed answers
└── app.py                                  # Streamlit demo
```

The source list, dataset builder, pilot questions, retrieval and answer scripts, pilot evaluation runner, saved-results dashboard, and demo are in place. The dataset builder writes to `data/processed/`, and the evaluation runners write to `evaluation/results/`. The local lexical, BGE-M3, hybrid, and reranked comparison is in place; the Milvus/PostgreSQL production retrieval stack remains planned.

## Inputs and outputs

| Stage | Input | Output |
| --- | --- | --- |
| Dataset preparation | Khmer policy PDFs and their source records | UTF-8 JSONL with one candidate passage per line and its document and page metadata |
| Retrieval | A Khmer question and the indexed passages | Ranked passages with their source metadata |
| Answer generation | A Khmer question and selected evidence passages | Source sentences with citations, or the insufficient-evidence message |
| Evaluation | Khmer questions with verified answers and excerpts, plus unanswerable questions | Retrieval and answer-quality scores for each configuration |

## 1. Set up Python

Open the project folder in VS Code and run these commands in its PowerShell terminal. Install Python first if `python --version` fails. If your Windows installation uses the Python launcher, use `py -m venv .venv` to create the environment.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force data\pdfs
```

`requirements.txt` includes the PDF, OCR, lexical retrieval, BGE-M3, and Streamlit dependencies. The Khmer OCR model files are separate; install them as described in the OCR sections.

## 2. Download the first Khmer PDF

Open the Khmer resource, click **Download**, and save it in `data\pdfs` with the exact filename shown.

| Source | Filename |
| --- | --- |
| [Education Strategic Plan 2024–2028, second edition](https://efms.moeys.gov.kh/details/516) | `education-strategic-plan.pdf` |
| [Teacher Policy Action Plan 2024–2030](https://data.opendevelopmentcambodia.net/en/laws_record/teacher-policy-action-plan-2024-2030/resource/75d0ddbe-3b1b-406f-9577-51abc30cdd50) | `teacher-policy-action-plan.pdf` |
| [Action Plan on Inclusive Education 2024–2028](https://data.opendevelopmentcambodia.net/library_record/action-plan-on-inclusive-education-2024-2028/resource/11eabefa-df05-405b-a62d-e9d842b8bc58) | `inclusive-education-action-plan.pdf` |

Start with the Education Strategic Plan. Open it and try copying a Khmer paragraph into VS Code. If the copied text is unreadable, try another listed PDF with selectable Khmer text. Scanned pages may need OCR.

## 3. Generate and review the pilot dataset

```powershell
.\.venv\Scripts\python.exe src\prepare.py --source education-strategic-plan
```

Open `data/processed/education-strategic-plan.jsonl`. Each record has `passage_id`, `document_id`, `document_title`, `source_url`, `pdf_page`, and `text`. The page number starts at 1 and follows the PDF viewer's page position. It can differ from the number printed on the page.

The script normalizes Unicode and whitespace and keeps text blocks with at least 30 Khmer letters. Compare several output passages with their cited pages. Look for broken Khmer characters, incorrect reading order, repeated headers, and split tables. Treat the printed total as a count of candidate passages.

The Ministry's second edition yielded 3,886 candidates from 245 PDF pages. The rendered Khmer is readable, but the embedded text has incorrect Khmer characters on sampled pages. Use this output for extraction diagnostics. Before indexing it, verify a Khmer OCR sample against the page images or find a copy with reliable embedded text.

Use [the four manually transcribed pilot passages](data/pilot/passages.jsonl) to check the retrieval and citation pipeline while corpus cleanup is underway. All four come from PDF page 12, which is printed as page 6. They cover the pilot questions and are suitable for a smoke test.

The eight full reform descriptions from the same page (reforms 5–12) were also transcribed into [reviewed-page-12-passages.jsonl](data/pilot/reviewed-page-12-passages.jsonl) and checked against the page image. They are not separate retrieval targets; the demo uses them to expand the concise page-12 headings after retrieval so the answer model sees the complete source text.

### Khmer OCR check

On PDF page 12, Tesseract with the Khmer `tessdata_fast` model and automatic layout matched three of the four verified headings after Unicode and whitespace normalization. Embedded PDF text matched zero. Automatic layout dropped reforms 6–8; the single-block layout with `tessdata_best` recovered them, though the text still contains character errors. The automatic output also contained stray lines, so this page still needs review before it can enter the full dataset.

To repeat the test from the project folder with Python and PyMuPDF available:

```powershell
New-Item -ItemType Directory -Force .venv/khmer-ocr
curl.exe -fLsS https://raw.githubusercontent.com/tesseract-ocr/tessdata_fast/main/khm.traineddata -o .venv/khmer-ocr/khm.traineddata
python -m pip install --target .venv/khmer-ocr/site tesserocr pillow
$env:PYTHONPATH = (Resolve-Path .venv/khmer-ocr/site).Path
$env:PYTHONIOENCODING = 'utf-8'
python src/check_ocr.py
```

The script saves the 300 DPI render and the raw OCR text in `data/processed/` and prints which headings matched.

A targeted crop with the Khmer `tessdata_best` model recovered the missing reform 8 heading. It inserted a stray slash inside the heading, so it passed only the slash-tolerant comparison. A later single-block run of the full page supersedes the crop for the description text, but the crop remains a quick heading check. To repeat the comparison, add the model and rerun the script:

```powershell
New-Item -ItemType Directory -Force .venv/khmer-ocr/best
curl.exe -fLsS https://raw.githubusercontent.com/tesseract-ocr/tessdata_best/main/khm.traineddata -o .venv/khmer-ocr/best/khm.traineddata
python src/check_ocr.py
```

The targeted OCR text is saved separately as `data/processed/ocr-page-12-reform-8.txt`.

### OCR selected pages

With the higher-accuracy model installed and `PYTHONPATH` set as above, run:

```powershell
python src/ocr.py data/pdfs/education-strategic-plan.pdf --pages 7 11 13 25
```

The command writes a PNG and raw Khmer text file for each one-based PDF page, plus a JSONL report with page numbers and OCR confidence. Use `--layout column` for a single text column, `--layout block` for uniform text, and `--output` to keep experiments in separate folders. Records are marked `unreviewed`. Confidence is the OCR engine's score and does not measure verified text accuracy.

| PDF page | Layout | OCR review |
| --- | --- | --- |
| 7 | Prose and a chapter heading | Recognized the chapter heading and year range but introduced a stray one-character line and misplaced a vowel in the heading. |
| 11 | Bulleted policy items | Recovered the heading on establishing a brain bank for education. The rest of the page needs line-by-line review. |
| 13 | Numbered reforms | Recovered the reform 13 heading on technical education. A stray slash followed the heading, and the next lines contained character errors. |
| 25 | Prose and charts | Recovered the opening sentence about lower-secondary repetition rates, with spelling errors. Chart labels and values need to be checked against the image. |

Rerunning the same pages with single-block layout improved the text substantially. Page 7 recovered the full prose and the 41.0 and 36.0 percent figures, page 11 completed the truncated reform 4 sentence, and page 13 recovered the previously missing middle bullet. Page 12 now includes reforms 6–8. The combined output is in `data/processed/ocr-review-block/`:

```powershell
python src/ocr.py data/pdfs/education-strategic-plan.pdf --pages 7 11 12 13 25 --layout block --output data/processed/ocr-review-block
```

Block layout still makes systematic mistakes such as `ក្នុង`→`ក្នង`, `ឆ្នាំ`→`ធ្នាំ`, `មជ្ឈ`→`មជ្ល`, `បណ្តុះ`→`បណ្តះ`, `ចំណេះ`→`បំណេះ`, `ចំនួន`→`បំនួន`, `វិមជ្ឈការ`→`វិមជ្ឍការ`, and `A, B, C`→`/ 8, ០`, so line-by-line review is still required.

To check a wider sample, the same block layout was run on pages 1–50:

```powershell
python src/ocr.py data/pdfs/education-strategic-plan.pdf --pages (1..50) --layout block --output data/processed/ocr-review-block-50
```

The run produced 50 records with mean confidence 76.1 (range 0–88). Page 6 is blank, page 1 is the cover, and table/chart pages such as 25 and 50 still interleave columns and values. Prose pages are usable after review, but the output is not indexed directly.

#### Reviewed passages and retrieval check

Thirteen excerpts from PDF pages 7, 11, 13, 18, 20, 31, 40, and 42 were checked against the page renders, corrected, and saved in [reviewed-ocr-passages.jsonl](data/pilot/reviewed-ocr-passages.jsonl). They cover the education brain bank, teacher redeployment, the shift from agriculture to industry, technical education, new generation schools, primary enrollment and survival, repetition and early-grade reading, overseas scholarships, decentralization and sub-decree 213, and the education budget. The original OCR files remain available for comparison.

#### Page-18–42 review batch

Each new excerpt was compared with a rendered crop of its PDF page before it was added.

| PDF page | Excerpt | Verified detail |
| --- | --- | --- |
| 18 | Primary enrollment | 98.2% in 2013-14 to 95.8% in 2022-23 |
| 18 | Primary survival | 55.6% to 77.5% |
| 20 | Primary repetition | 6–7%; 6.3% in 2018-19 to 7.9% in 2020-21; boys 9.7% |
| 20 | Early-grade reading | 22 provinces; grade 2 in 19; grade 3 in Kampong Chhnang; math packages in 8 and 6 |
| 31 | Overseas scholarships | 6,253 students; 1,992 female (31.86%); Thailand 1,607 total, 638 female |
| 40 | Decentralization review | 573 functions and sub-functions |
| 40 | Sub-decree 213 | Dated 28 July 2023; three transferred functions |
| 42 | Education budget | 2.6% of GDP in 2022; about 12% of public spending; about 15% of current spending |

The enrollment question (`ocr-006`) first ranked the survival passage above the enrollment passage. Changing the wording from `ទៅប៉ុន្មាន` to `មកនៅត្រឹមប៉ុន្មាន` made the enrollment passage rank first. The 13-question OCR check then scored Hit@1 13/13 and MRR 1.000.

Run the lexical retrieval check with the [13 reviewed Khmer questions](evaluation/ocr-questions.jsonl):

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python src/retrieve.py --backend lexical --passages data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/ocr-questions.jsonl --top-k 1
```

The correct evidence ranked first on all 13 questions (Hit@1 13/13 and MRR 1.000). This is a retrieval smoke test on 13 passages. The chart text and the rest of the OCR pages still need review before indexing.

When the pilot looks usable, download the other two PDFs and run:

```powershell
.\.venv\Scripts\python.exe src\prepare.py
```

This writes `data/processed/passages.jsonl`. If a PDF is missing, check the filename against the table. If the script finds no usable text, check the PDF's text layer. To add another policy document, give it a unique ID in `data/sources.json` and save the PDF as `data/pdfs/<id>.pdf`. Expand toward 2,000 usable passages after reviewing extraction quality.

## 4. Write five pilot questions

Start with [the five pilot questions](evaluation/questions.jsonl). The four answerable questions use headings on PDF page 12 of the Ministry's second edition, and the fifth checks abstention. For each new question, save a question ID, the question, whether it is answerable, and, where applicable, the reference answer, document ID, PDF page, and supporting excerpt. Page and excerpt labels let you reuse the same questions when you change how passages are split.

## 5. Build vector search and generate the first answer

### Local BGE-M3 retrieval

With Ollama running, install the embedding model once. From the project root, run the pilot and compare lexical, BGE-M3, and hybrid retrieval without invoking Qwen.

```powershell
ollama pull bge-m3
.\.venv\Scripts\python.exe src/retrieve.py --backend bge-ollama --top-k 1
.\.venv\Scripts\python.exe src/retrieve.py --backend hybrid --top-k 1
.\.venv\Scripts\python.exe evaluation/retrieval.py
.\.venv\Scripts\python.exe -m unittest discover -s evaluation
```

In the Streamlit sidebar, choose **Lexical**, **BGE-M3**, or **Hybrid** under **Retrieval method**. Lexical search remains the default. All options use the same 17 demo passages, page 12 expansion and Qwen answer model. Switching methods clears the previous answer. The command-line answer and evaluation scripts also accept `--backend bge-ollama` and `--backend hybrid`.

The local backend normalizes 1,024-dimensional embeddings and ranks by cosine similarity. It caches passage vectors in `data/processed/bge-m3/`, keyed by the installed model digest and ordered passage texts. Changing either creates a new matrix. Each query is embedded at request time.

Hybrid retrieval combines the lexical and BGE-M3 rankings. For each query, each ranking's scores are min-max normalized over the candidate passages, averaged with equal weight, and sorted. Lexical order breaks a fused tie. The hybrid backend uses the Ollama embedding model.

The comparison uses the original combined and held-out candidate sets and a pooled set of 24 passages. Each answerable question has one labeled evidence target. A match requires the correct document, page and excerpt. With one target, Recall@5 equals Hit@5. The two unsupported questions are excluded because abstention requires answer generation. Scores on these regression questions do not estimate performance on unseen documents.

| Method on 24 passages | Hit@1 | Hit@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| Character trigrams | 26/26 | 26/26 | 1.000 | 1.000 |
| BGE-M3 via Ollama (`790764642607`) | 25/26 | 26/26 | 0.981 | 0.986 |
| Hybrid (lexical + BGE-M3) | 26/26 | 26/26 | 1.000 | 1.000 |

All three methods scored 17/17 and 9/9 at rank one when the sets were searched separately. In the pooled [run](evaluation/results/retrieval-bge-ollama.json), BGE-M3 ranked the page 11 reform passage above the page 59 evidence for `heldout-008`; hybrid restored page 59 to rank one. These passages are genuinely ambiguous: page 11 says 20 ethnic teachers were included in the state framework, while page 59 says 50. The question does not specify the period or program, so the single target should be clarified in a future version rather than fitted to this held-out run. The demo still defaults to lexical search.

### Hugging Face alternative

The separate `bge` backend uses Sentence Transformers and its own model cache. Installing the Ollama model does not populate this cache. The reported vector scores use `bge-ollama`.

`src/retrieve.py` runs the pilot retrieval check and reports Hit@1 and MRR for the answerable questions. With your Python environment set up, run:

```powershell
.\.venv\Scripts\python.exe -m pip install sentence-transformers
.\.venv\Scripts\python.exe src\retrieve.py --top-k 1
```

The default backend loads BGE-M3 from Hugging Face. For a local smoke test without downloading model weights, run `src/retrieve.py --backend lexical --top-k 1` with the same Python executable. This mode ranks by matching character trigrams. Three or more characters are needed to form a trigram. The four-passage pilot checks the workflow, and the larger held-out evaluation measures retrieval quality.

Review the top-ranked passage for each answerable question. Then run the answer pilot with Ollama running locally and `qwen2.5:3b` installed:

```powershell
.\.venv\Scripts\python.exe src\answer.py --pilot
```

Run `src/answer.py` without arguments to enter a question interactively. The script defaults to lexical retrieval and `gemma4:e2b`. Pass `--backend bge` to use BGE-M3 when its weights are available. The model receives up to three passages. The script maps selected sentences back to the retrieved passages and prints the title, page, excerpt, and link. Check the substance of each answer against the cited excerpt and check whether the receipt question produces the insufficient-evidence message.

### First answer test: problem and solution

The first five-question answer pilot exposed an answer-quality problem. The old prompt asked for a short Khmer string, and retrieval supplied only the concise page-12 headings. Qwen returned fragments such as `១១` for the reform 14 question, or echoed the heading `ការងារអធិការកិច្ច` when asked what inspection work was, instead of writing an explanation. Only two of the five answers were correct; two were wrong even though the citations were correct, and the abstention was correct. In the earlier combined one-passage run, the model also repeated the reform number when asked about an institution and named the ministry when asked what it created.

The cause was the combination of a short-answer prompt, heading-only context, and no validation for unsupported or incomplete answers. The fix has four parts:

1. The prompt now requests one complete Khmer sentence, an `answerable` flag, and empty answer and citations when the passages cannot support the question.
2. `src/answer.py` rejects empty answers, answers without Khmer text, answers that only repeat the question, unknown citations, and malformed JSON; the last case returns the Khmer insufficient-evidence message.
3. The output limit increased from 256 to 512 tokens so Khmer sentence answers are less likely to be truncated.
4. Retrieval still uses the concise page-12 headings, but the selected heading is expanded to its full reviewed description from [reviewed-page-12-passages.jsonl](data/pilot/reviewed-page-12-passages.jsonl) before generation. `evaluation/run.py --expansion` applies the same step.

The combined eight-question run after the fix produced a complete sentence or a correct abstention for every question. Retrieval ranked the reference evidence first for all seven answerable questions (Hit@1 7/7), all seven answers cited the reference evidence, and the out-of-scope question was declined. Exact wording match was 0/7 because the answers are now complete sentences rather than reference fragments; a manual spot-check found the reference fact or entity in all seven answerable answers, although some answers were longer or less fluent than the reference. See [the expanded page-12 report](evaluation/results/combined-pilot-expanded-top1.json).

## 6. Add hybrid retrieval

The local demo already fuses lexical and BGE-M3 scores in `src/retrieve.py` and selects **Hybrid** in the sidebar. The production version will:

1. Store the vectors and passage IDs in Milvus.
2. Apply the same Khmer word segmentation to passages and queries. Index the segmented text in PostgreSQL and return ranked passage IDs from keyword search.
3. Combine the vector and keyword rankings with Reciprocal Rank Fusion using the shared passage IDs.
4. Run the BGE reranker on the strongest candidates. Record results before and after reranking so you can measure its effect.

## 7. Run the final evaluation

### Fifty-question comparison

Use the [comparison split](evaluation/comparison-questions.jsonl) with [compare.py](evaluation/compare.py). Each question has an evidence list so comparisons can require two distinct passages. The split contains 12 factual, 12 paraphrased, 10 numerical, 6 multi-evidence and 10 unsupported questions. All 50 are new prompts about the same 24 reviewed passages. The original pilot and regression files remain separate.

With the project dependencies installed, start Ollama and run these commands in PowerShell. The first three commands install the models. The reranker installer checks the SHA-256 digests of the pinned tokenizer and INT8 model.

```powershell
ollama pull bge-m3
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe src/rerank.py
.\.venv\Scripts\python.exe evaluation/validate_dataset.py
.\.venv\Scripts\python.exe -m unittest discover -s evaluation
.\.venv\Scripts\python.exe evaluation/compare.py --answers
```

Omit `--answers` to run only retrieval. The default rerun files are `comparison-rerun.json` and `retrieval-rerun.json` in `evaluation/results/`. The [saved comparison](evaluation/results/final-comparison.json) contains rankings and generated answers in question ID order. `--rescore final-comparison.json --output <name>` recomputes metrics from a saved report only after its question and corpus fingerprints match; specify `--output` to choose where the rescored copy is written.

The CLI backend `hybrid-rerank` uses a [quantized BGE reranker](https://huggingface.co/onnx-community/bge-reranker-v2-m3-ONNX/tree/6f5ff65298512715a1e669753bc754d2bc8f367b) on CPU. It reads each question together with each of the top five hybrid passages, then reorders those five by the model's score. Candidates below rank five retain their original order. This design can change Hit@1 and nDCG@5 but cannot change Recall@5. The Streamlit demo retains its three original search options.

Retrieval uses 40 answerable questions. Hit@1 counts any relevant first result. Recall@5 averages the fraction of required passages found for each question. MRR uses the first relevant rank. nDCG@5 credits all labeled passages with a discount for lower positions. The original Qwen answer comparison supplies the raw top two passages per question, including for unsupported cases, without page 12 expansion; when methods retrieve the same ordered pair, the runner reuses the generated answer and timing. The extractive replays in `evaluation/answer_comparison.py` instead call `select_context()` on each method's frozen ranking to resolve explicitly named numbered reforms before generation.

### Comparison results

The [saved rankings and answers](evaluation/results/final-comparison.json) and [question-by-question review](evaluation/results/comparison-review.csv) cover one document and one run. The question IDs below refer to [comparison-questions.jsonl](evaluation/comparison-questions.jsonl). Other datasets can reuse the same IDs.

| Retrieval | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | All evidence in top 2 | Batch seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical | 37/40 | 40/40 | 98.75% | 0.963 | 0.961 | 37/40 | 1.41 |
| BGE-M3 | 39/40 | 40/40 | 100% | 0.988 | 0.989 | 39/40 | 2.93 |
| Hybrid | 39/40 | 40/40 | 98.75% | 0.988 | 0.981 | 39/40 | 1.39 |
| Hybrid + BGE reranker | 39/40 | 40/40 | 98.75% | 0.988 | 0.983 | 38/40 | 39.26 |

The batch times cover 50 queries and include model initialization and cache effects. For `final-037`, hybrid put the second required passage sixth, outside the reranker shortlist. For `final-038`, reranking moved one required passage to third place. The answer model then received only one of the two required passages. Raw ranking metrics are unchanged; heading-aware context selection later resolved the requested reform headings from the full ranking for answer generation.

| Qwen configuration | Meets reference /40 | All sources cited /40 | Numeric coverage /10 | Correct refusals /10 | False refusals /40 | Character F1 | Mean answer seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| No passages | 0 | — | 0 | 10 | 40 | 0.000 | 0.85 |
| Lexical | 16 | 33 | 6 | 4 | 4 | 0.311 | 2.55 |
| BGE-M3 | 13 | 35 | 4 | 2 | 4 | 0.297 | 2.75 |
| Hybrid | 18 | 35 | 5 | 2 | 3 | 0.331 | 2.56 |
| Hybrid + BGE reranker | 14 | 34 | 5 | 2 | 3 | 0.316 | 2.66 |

“Meets reference” is a provisional AI review of this run. It credits answers that convey the requested facts without material unsupported additions, allowing awkward phrasing. These labels need independent Khmer review and are **not** recomputed on a rerun. All other columns are calculated from the saved outputs. Numeric coverage checks for the presence of the reference values. Character F1 measures overlap after whitespace and punctuation normalization. Exact wording matches were zero for all methods.

The no-passage prompt produced the same refusal on all 50 questions, with two different final punctuation marks. Both count as abstentions. This baseline is sensitive to the prompt. For unsupported cases, the rate of answering without evidence was 6/10 for lexical and 8/10 for each vector-based method. This measures failures to abstain on those ten cases only.

**Main finding.** Hybrid produced the most answers meeting the reference in this review, but only 18 of 40 passed. In `final-041` the hybrid answer used a participant count as a course duration. In `final-045` it mixed a teacher allowance with a scholarship question. Improve evidence checks for units and entities before adopting a slower reranker. Use a fresh document for the next independent test.

### Original five-question pilot

Run the five-question pilot with Ollama and `qwen2.5:3b` available:

```powershell
python evaluation\run.py
```

The [pilot report](evaluation/results/pilot.json) records Hit@1 of 4/4, MRR of 1.000, reference evidence cited for 4/4 answerable questions, and correct abstention on the one unanswerable question. Exact match was 0/4 because it requires the reference wording after punctuation and Unicode normalization. Manual review counted two answers as correct. Review the generated answer alongside its reference and cited passage before judging correctness.

Compare paragraph-based and fixed-length character chunking using the same labeled excerpts. Keep chunks tied to their original PDF pages. Use a held-out set of questions to compare LLM-only, vector RAG, and hybrid RAG with the same LLM. Report Hit@5, Recall@5, MRR, and nDCG@5 for retrieval configurations. Review answer correctness, faithfulness to the evidence, citation accuracy, unsupported claims, and abstention on unanswerable questions.

### Combined pilot

The combined run used seven reviewed passages and eight questions before the page-7 and page-11 excerpts were added. The lexical backend ranked the reference evidence first for all seven answerable questions. Both runs cited the reference evidence on all seven and declined the out-of-scope question.

| Passages supplied to Qwen | Correct by manual review | Exact wording matches |
| --- | --- | --- |
| [Three](evaluation/results/combined-pilot.json) | 2/7 | 0/7 |
| [One](evaluation/results/combined-pilot-top1.json) | 5/7 | 2/7 |

With one heading-only passage, the earlier prompt still repeated the reform number when asked about an institution and named the ministry when asked what it created. The comparison uses one document and a small pilot. Questions needing evidence from multiple passages still need a separate evaluation.

The [expanded page-12 run](evaluation/results/combined-pilot-expanded-top1.json) keeps the same one-passage retrieval but replaces a retrieved page-12 heading with its full reviewed description before generation. Retrieval, citation, and abstention metrics were unchanged (Hit@1 7/7, reference evidence cited 7/7, correct abstention 1/1). Exact wording match was 0/7 because the model now writes complete sentences; a manual spot-check found the reference fact or entity in all seven answerable answers, although some answers were longer or less fluent than the reference.

```powershell
python evaluation/run.py --passages data/pilot/passages.jsonl data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/questions.jsonl evaluation/ocr-questions.jsonl --top-k 1 --output evaluation/results/combined-pilot-top1.json
python evaluation/run.py --passages data/pilot/passages.jsonl data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/questions.jsonl evaluation/ocr-questions.jsonl --expansion data/pilot/reviewed-page-12-passages.jsonl --top-k 1 --output evaluation/results/combined-pilot-expanded-top1.json
```

### Expanded reviewed-OCR run

After the page-18–42 batch, the combined set contains 17 passages and 18 questions (17 answerable plus the out-of-scope pilot question). Lexical retrieval ranked the reference evidence first for all 17 answerable questions (Hit@1 17/17, MRR 1.000).

```powershell
python evaluation/run.py --passages data/pilot/passages.jsonl data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/questions.jsonl evaluation/ocr-questions.jsonl --expansion data/pilot/reviewed-page-12-passages.jsonl --top-k 1 --output evaluation/results/combined-pilot-numeric-top1.json
```

The first Qwen run, before numeric validation, cited the reference evidence on 15/17 and incorrectly declined `ocr-009` and `ocr-011`; `ocr-006` omitted the starting rate and `ocr-010` wrote 6,283 instead of 6,253. The report is [combined-pilot-review-batch-top1.json](evaluation/results/combined-pilot-review-batch-top1.json).

#### Numeric grounding fix

`src/answer.py` now normalizes Khmer and Arabic digits, validates every number in the generated answer against the supplied passages, retries once when a number is missing or unsupported, and falls back to the exact source sentence when validation still fails.

| Question | Earlier failure | Latest answer |
| --- | --- | --- |
| `ocr-006` | Starting rate omitted | 98.2% in 2013-14 to 95.8% in 2022-23 |
| `ocr-009` | False abstention | 22 provinces |
| `ocr-010` | 6,283 instead of 6,253 | 6,253 students; 1,992 female |
| `ocr-011` | False abstention | 573 functions and sub-functions |

The rerun cited the reference evidence for all 17 answerable questions (17/17), correctly declined the out-of-scope question (1/1), and kept exact wording match at 0/17 because answers are full sentences. The requested fact or number appeared in all 17 answerable answers, though some are awkward, so manual fluency review is still required. See [combined-pilot-numeric-top1.json](evaluation/results/combined-pilot-numeric-top1.json).

### Held-out evaluation

Block-layout OCR covered PDF pages 43–60 of the Education Strategic Plan. The [seven passages](data/pilot/heldout-ocr-passages.jsonl) come from pages 44, 46, 49, 58, 59, and 60. The [ten questions](evaluation/heldout-questions.jsonl) include nine with supporting excerpts and one without supporting evidence. Character-trigram retrieval searched only these seven passages and supplied the top result to Qwen 2.5 3B.

| Measure | [Saved run](evaluation/results/heldout-qwen-top1.json) |
|---|---:|
| Expected passage ranked first (Hit@1) | 9/9 |
| Mean reciprocal rank | 1.00 |
| Answer cited the expected passage | 8/9 |
| Answer matched the reference wording exactly | 1/9 |
| Correct abstention on unsupported questions | 0/1 |

Qwen declined `heldout-001` despite receiving the correct page 44 passage. For `heldout-010`, it answered a question about the 2025 education budget without supporting evidence. Exact matching misses valid wording differences. For example, `heldout-002` gives the expected count of eight priorities in a longer answer. Check each claim against the excerpt before scoring factual accuracy.

This small, single-document test includes only one unsupported question. It cannot establish how reliably the model abstains or how retrieval performs across the full corpus.

#### Grounding changes and regression results

Before calling Qwen, the system can copy a unique matching headcount sentence, preserving qualifiers such as “more than” in the page 44 answer. For numeric questions specifying dollars or riel, it filters out passages missing the currency or an explicitly requested year. These checks resolved both observed errors. A matching currency and year alone cannot establish that a passage describes the right budget.

| Run | Hit@1 | Expected citation | Correct abstention | Exact wording |
|---|---:|---:|---:|---:|
| [Held-out rerun](evaluation/results/heldout-grounding-top1.json) | 9/9 | 9/9 | 1/1 | 0/9 |
| [Combined pilot rerun](evaluation/results/combined-grounding-top1.json) | 17/17 | 17/17 | 1/1 | 0/17 |

The new answer to `heldout-006` gives the same allowance of ៨ សែនរៀល in a longer sentence, so the exact match count dropped by one. These questions now serve as regression tests because they informed the changes. Run `python evaluation/test_grounding.py -v` for offline checks.

#### Numeric answer validation

The validator checks numbers against cited passages, preserves decimals, and checks percentage endpoints in source order. A year cannot substitute for a percentage. When the subject and requested percentages match a unique source sentence, the system can quote it with its school years. The parser treats groups of three digits after a separator as thousands, so three-place decimals can be ambiguous.

For answerable numeric questions, `reference_numbers_present_count` counts answers containing every distinct reference number. The same check was applied to the saved grounding runs for comparison.

| Dataset | Previous coverage | New coverage | Expected citation | Correct abstention |
|---|---:|---:|---:|---:|
| [Combined pilot](evaluation/results/combined-numeric-v2-top1.json) | 10/11 | 11/11 | 17/17 | 1/1 |
| [Held-out regression set](evaluation/results/heldout-numeric-v2-top1.json) | 8/9 | 8/9 | 9/9 | 1/1 |

The answer for `ocr-007` now includes both school years. The answer for `heldout-003` gives the count and lists all five standards but omits the numbered list labels. The metric counts those labels and does not penalize extra numbers. Review units, context, and factual accuracy separately.

To test the current code with Ollama running and `qwen2.5:3b` installed, save the new output separately to preserve the baseline.

```powershell
.\.venv\Scripts\python.exe evaluation/run.py --backend lexical --model qwen2.5:3b --top-k 1 --passages data/pilot/heldout-ocr-passages.jsonl --questions evaluation/heldout-questions.jsonl --output evaluation/results/heldout-rerun.json
```

### Khmer evidence selection

The demo and `src/answer.py` now default to Gemma 4 E2B. Before selection, `select_context()` in `src/retrieve.py` resolves explicitly named numbered reforms across the full ranking, so requested headings are supplied even when one lies below the raw top two. The selector receives numbered Khmer sentences. It can return a sentence number or zero to decline. The application copies the source text and resolves citations. It checks explicit units, grades, dates and other constraints before selection. Two-source comparisons require a selection from each passage. The result presents the two quotes in the order resolved from the ranking and any requested reform numbers, without generating a new factual claim.

To compare the installed models on the same saved hybrid rankings, run the following from the project root. This reuses the question and passage fingerprints in [the original run](evaluation/results/final-comparison.json). The original `evaluation/compare.py` keeps the earlier free-form Qwen pipeline for reproducibility.

```powershell
ollama pull gemma4:e2b
ollama pull qwen2.5:3b
.\.venv\Scripts\python.exe evaluation/answer_comparison.py
.\.venv\Scripts\python.exe -m unittest discover -s evaluation
```

| Hybrid answer pipeline | All required sources cited /40 | False refusals /40 | Correct refusals /10 | Reference numbers present /10 |
|---|---:|---:|---:|---:|
| Original Qwen generation | 35 | 3 | 2 | 5 |
| [Qwen sentence selection](evaluation/results/extract-hybrid-qwen2.5-3b.json) | 19 | 17 | 10 | 9 |
| [Gemma sentence selection](evaluation/results/extract-hybrid-gemma4-e2b.json) | 40 | 0 | 10 | 10 |

In the frozen hybrid rankings, `final-037` places reform 14 sixth, outside the raw top two. `select_context()` looked up both requested reform headings across the full ranking and supplied them to Gemma, which cited both. Gemma thus selected both required sources for all six comparisons. The hybrid replay met all 40 evidence requirements without a false refusal; Qwen improved slightly but remained unreliable. Separate lexical top-one checks retained all expected citations in the [combined pilot](evaluation/results/combined-extract-gemma.json) and [held-out regression run](evaluation/results/heldout-extract-gemma.json).

These are development results. The same questions informed the filters, and some cases are handled by rules before the model runs. Citation and number coverage do not measure factual correctness. A quote can include several statistics or require context from the preceding sentence. Gemma's character F1 was 0.282, compared with 0.331 for the original hybrid run. Review the new answers independently before claiming an accuracy improvement.

A quick Khmer review of the saved Gemma outputs found direct source sentences rather than generated paraphrases, with all ten unsupported questions declined. Five of the six two-source answers present the quotes in the question's order; `final-038` lists survival before enrollment because that is the hybrid context order, opposite to the question. The longest saved answer is 416 characters (`final-039`) and includes extra detail from the source. This is a presentation and concision limitation, not an unsupported claim.

### Evaluation dashboard

The [dashboard](evaluation/dashboard.py) reads the saved JSON reports and the pooled corpus without invoking Ollama. Run it from the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run evaluation/dashboard.py
```

It has three tabs: **Retrieval comparison** shows method metrics and a chart plus the question-type distribution; **Answer pipelines** compares the original Qwen run with Qwen and Gemma sentence selection; **Question review** selects any of the 50 questions and shows the expected evidence, each method's ranks for those passages, the saved Khmer answer, and expandable cited passages. The charts use Streamlit's built-in Vega-Lite support, so no plotting dependency is added. `evaluation/test_dashboard.py` smoke-tests loading, multi-evidence review (`final-038`), and unsupported-question review (`final-041`).

### Independent teacher-plan evaluation

The [fresh split](evaluation/teacher-plan-questions.jsonl) tests the frozen pipeline on the 60-page **Teacher Policy Action Plan 2024–2030** rather than the Education Strategic Plan. Sixteen reviewed passages come from PDF pages 6–11 and 53–55. The raw OCR outputs and page images remain untracked; each passage was checked against the page image before adding it to [teacher-plan-reviewed-passages.jsonl](data/pilot/teacher-plan-reviewed-passages.jsonl). The split has 20 questions: 6 factual, 3 paraphrased, 6 numerical, 2 multi-evidence, and 3 unsupported. Its IDs, passages, and question texts do not overlap the frozen 24-passage/50-question benchmark.

```powershell
.\.venv\Scripts\python.exe evaluation/validate_dataset.py
.\.venv\Scripts\python.exe evaluation/teacher_plan_comparison.py --answers
```

The validator checks both splits separately. The runner saves isolated results to [teacher-plan-fresh.json](evaluation/results/teacher-plan-fresh.json), fingerprints the fresh corpus and questions, and runs grounded Gemma sentence selection for all four retrieval methods plus the Qwen baseline on hybrid retrieval.

| Retrieval | Hit@1 | Hit@5 | Recall@5 | MRR | nDCG@5 | All evidence in top 2 | Batch seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lexical | 13/17 | 17/17 | 100% | 0.855 | 0.891 | 15/17 | 1.29 |
| BGE-M3 | 15/17 | 17/17 | 100% | 0.931 | 0.950 | 15/17 | 0.78 |
| Hybrid | 15/17 | 17/17 | 100% | 0.931 | 0.944 | 15/17 | 0.57 |
| Hybrid + BGE reranker | 17/17 | 17/17 | 100% | 1.000 | 1.000 | 17/17 | 11.75 |

| Answer configuration | All required sources cited /17 | False refusals /17 | Correct refusals /3 | Reference numbers present /6 | Character F1 | Mean answer seconds |
|---|---:|---:|---:|---:|---:|---:|
| Gemma, lexical | 12 | 2 | 3 | 5 | 0.4106 | 0.661 |
| Gemma, BGE-M3 | 11 | 2 | 3 | 4 | 0.4034 | 0.268 |
| Gemma, hybrid | 10 | 2 | 3 | 4 | 0.4069 | 0.263 |
| Gemma, hybrid + reranker | 13 | 2 | 3 | 4 | 0.4281 | 0.275 |
| Qwen baseline, hybrid | 13 | 3 | 1 | 5 | 0.4496 | 3.530 |

Reranked retrieval placed both required passages in the top two for every answerable question and improved Gemma citation coverage from 10/17 to 13/17. Flat retrieval missed the action-list passage for `teacher-012` and the strategy-4 passage for `teacher-011`; reranking recovered both. The remaining grounded failures are real pipeline limitations exposed by the fresh wording:

- `teacher-007` compares reading results across PISA-D 2019 and NLA 2021. Every method falsely refuses because `compatible()` requires every year mentioned in the question to appear in each individual passage.
- `teacher-008` asks for teacher-educator qualification rates at provincial and regional centers. Every method falsely refuses because the place filter reads the phrase containing `ខេត្ត` as a province constraint.
- `teacher-015` cites the teacher-development committee sentence instead of working-group item 6, and `teacher-016` cites the 2019 review instead of the 2026 midterm-review row. Both errors remain after reranking.
- The Qwen hybrid baseline cites all required passages on 13/17 answerable questions and gets 5/6 reference numbers, but correctly declines only 1/3 unsupported questions and answers 2 unsupported questions with unrelated passages.

These are single-run results on one fresh document and a small split. They do not change the frozen 50-question report or the earlier regression reports.

## 8. Run the demo

`app.py` implements the demo. Start Ollama with `gemma4:e2b` available, then run:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The demo searches 17 passages and uses up to two results. It resolves explicitly named numbered reform headings across the full ranking and expands page 12 descriptions. Try **តើកំណែទម្រង់ទី១០ និងទី១១ ខុសគ្នាត្រង់ណា?** and open the two numbered citations.

For some numeric questions the system can quote a matching sentence directly. Otherwise the selected model chooses a sentence number or declines. The application copies the original Khmer text and links it to its source. Open the citation to inspect the passage, PDF page and source link. Review factual accuracy and fluency separately from retrieval scores.

The demo was smoke-tested after the batch: `app.py` loads 17 passages, the five sidebar examples route to PDF pages 12, 13, 13, 18, and 42, and the Python compile check passes.

**Next milestone** Prepare the final report and presentation covering the frozen comparison, saved-results dashboard, and fresh-document teacher-plan evaluation.
