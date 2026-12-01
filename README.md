# Khmer Question Answering for Cambodian Education Policy

Group 01 · Advanced Programming for Data Science

The project answers Khmer questions about Cambodian education policies and strategic plans. Each answer should cite the document and PDF page that support it. When the retrieved passages provide insufficient evidence, the system should say so in Khmer.

See the [project proposal](Group01_proposal.pdf) for the full scope. The [source list](data/sources.json) and [dataset builder](src/prepare.py) are already in the project. Steps 4–8 describe the implementation work that follows dataset preparation.

## Current progress

| Work | Status |
| --- | --- |
| Source collection | Downloaded and opened the Ministry's 245-page Khmer Education Strategic Plan, second edition. The source list also includes two Khmer action plans for expanding the dataset. |
| PDF extraction | Ran `src/prepare.py` and generated 3,886 candidate passages with document and page metadata. Sampled text contains incorrect Khmer characters, so the full extraction needs verified OCR or a better text layer before indexing. |
| Khmer OCR | Tested PDF page 12 against four verified headings. Full-page OCR matched three exactly in order. A targeted crop recovered reform 8 with an extra slash. The full-page output still needs review before indexing. See the [Khmer OCR check](#khmer-ocr-check) for commands and output paths. |
| Pilot dataset | Transcribed four passages from PDF page 12 and verified the evidence links for four answerable questions. A fifth question asks for information outside the documents and tests abstention. |
| Retrieval | Implemented BGE-M3 and a character-trigram baseline in `src/retrieve.py`. The baseline ranked the correct evidence first for all four answerable pilot questions (Hit@1 of 4/4 and MRR of 1.000). BGE-M3 still needs a run with its model weights available. |
| Answer generation | Implemented `src/answer.py` using local Qwen through Ollama. The five-question run produced two correct answers, two incorrect answers with the right citations, and one correct abstention. Citation checks verified that unknown passage IDs are rejected. |

The verified pilot covers one page. The remaining work is to improve Khmer answer accuracy on a larger question set, clean and review the full corpus, run the vector and hybrid retrieval comparisons, and build the demo.

## Build flow

The OCR sample, lexical retrieval, and answer pilot have already been run. The next build step is to expand the reviewed Khmer passages and their matching evaluation questions.

1. [Set up Python and download a source PDF](#1-set-up-python). Start with the Education Strategic Plan so you can repeat the existing pilot.
2. [Verify Khmer OCR on selected pages](#ocr-selected-pages). Compare the text with the page image and correct Khmer characters, numbers, and reading order before using an excerpt.
3. [Prepare reviewed passages for retrieval](#reviewed-passages-and-retrieval-check). Split corrected text at paragraph or section boundaries and save one passage per JSONL line. Include a unique passage ID, document ID and title, source URL, one-based PDF page number, and passage text. Add questions with verified supporting excerpts for the new passages.
4. [Test retrieval and answer generation](#5-build-vector-search-and-generate-the-first-answer). Start with the lexical backend and check that the expected evidence ranks first on the small pilot. Run the Qwen pilot and check each Khmer answer against its cited excerpt. Include a question that should receive an insufficient-evidence response.
5. [Add hybrid retrieval](#6-add-hybrid-retrieval) and [evaluate the configurations](#7-run-the-final-evaluation). Use the same held-out questions to compare vector search, hybrid search, and reranking. Review answer accuracy and citation accuracy separately.
6. [Build the demo](#8-build-the-demo). Connect the question form to retrieval and answer generation, then check that a reviewer can open the cited PDF and locate the evidence.

## Project structure

```text
project/
├── README.md
├── Group01_proposal.pdf
├── data/
│   ├── sources.json                        # Document IDs, titles, and source links
│   ├── pdfs/                               # Downloaded Khmer policy PDFs
│   ├── pilot/
│   │   └── passages.jsonl                   # Four manually transcribed passages
│   └── processed/
│       ├── education-strategic-plan.jsonl   # Generated pilot passages
│       └── passages.jsonl                  # Generated passages from all sources
├── src/
│   ├── prepare.py                          # Extract passages and record PDF pages
│   ├── retrieve.py                         # Embed, search, fuse, and rerank passages
│   └── answer.py                           # Generate Khmer answers and resolve citations
├── evaluation/
│   ├── questions.jsonl                     # Questions, reference answers, and evidence
│   ├── run.py                              # Compare retrieval and answer configurations
│   └── results/                             # Metrics and reviewed answers
└── app.py                                  # Streamlit demo
```

The source list, dataset builder, pilot questions, retrieval and answer scripts, and pilot evaluation runner are in place. The dataset builder writes to `data/processed/`, and the evaluation runner writes to `evaluation/results/`. The full comparison and demo are planned.

## Inputs and outputs

| Stage | Input | Output |
| --- | --- | --- |
| Dataset preparation | Khmer policy PDFs and their source records | UTF-8 JSONL with one candidate passage per line and its document and page metadata |
| Retrieval | A Khmer question and the indexed passages | Ranked passages with their source metadata |
| Answer generation | The question and the top-ranked passages | A Khmer answer with citations, or an insufficient-evidence message |
| Evaluation | Khmer questions with verified answers and excerpts, plus unanswerable questions | Retrieval and answer-quality scores for each configuration |

## 1. Set up Python

Open the project folder in VS Code and run these commands in its PowerShell terminal. Install Python first if `python --version` fails. If your Windows installation uses the Python launcher, use `py -m venv .venv` to create the environment.

```powershell
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install pymupdf
New-Item -ItemType Directory -Force data\pdfs
```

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

### Khmer OCR check

On PDF page 12, Tesseract with the Khmer `tessdata_fast` model matched three of the four verified headings after Unicode and whitespace normalization. Embedded PDF text matched zero. OCR missed reform 8 in automatic, single-column, and single-block modes. The automatic output also contained stray lines, so this page still needs review before it can enter the full dataset.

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

A targeted crop with the Khmer `tessdata_best` model recovered the missing reform 8 heading. It inserted a stray slash inside the heading, so it passed only the slash-tolerant comparison. The crop is specific to this page and the surrounding OCR text still needs review. To repeat the comparison, add the model and rerun the script:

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

#### Reviewed passages and retrieval check

Three excerpts from PDF pages 11 and 13 were checked against the page renders, corrected, and saved in [reviewed-ocr-passages.jsonl](data/pilot/reviewed-ocr-passages.jsonl). They cover the education brain bank, technical education, and the number of new generation schools. The original OCR files remain available for comparison.

Run the lexical retrieval check with the [three new Khmer questions](evaluation/ocr-questions.jsonl):

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python src/retrieve.py --backend lexical --passages data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/ocr-questions.jsonl --top-k 1
```

The correct evidence ranked first on all three questions (Hit@1 of 3/3 and MRR of 1.000). This is a retrieval smoke test on three passages. The chart text and the rest of the OCR pages still need review before indexing.

When the pilot looks usable, download the other two PDFs and run:

```powershell
.\.venv\Scripts\python.exe src\prepare.py
```

This writes `data/processed/passages.jsonl`. If a PDF is missing, check the filename against the table. If the script finds no usable text, check the PDF's text layer. To add another policy document, give it a unique ID in `data/sources.json` and save the PDF as `data/pdfs/<id>.pdf`. Expand toward 2,000 usable passages after reviewing extraction quality.

## 4. Write five pilot questions

Start with [the five pilot questions](evaluation/questions.jsonl). The four answerable questions use headings on PDF page 12 of the Ministry's second edition, and the fifth checks abstention. For each new question, save a question ID, the question, whether it is answerable, and, where applicable, the reference answer, document ID, PDF page, and supporting excerpt. Page and excerpt labels let you reuse the same questions when you change how passages are split.

## 5. Build vector search and generate the first answer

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

Run `src/answer.py` without arguments to enter a question interactively. The script defaults to the lexical pilot backend. Pass `--backend bge` to use BGE-M3 when its weights are available. The model receives up to three passages. The script resolves cited IDs to the retrieved passages and prints the title, page, excerpt, and link. Check the substance of each answer against the cited excerpt and check whether the receipt question produces the insufficient-evidence message.

## 6. Add hybrid retrieval

1. Store the vectors and passage IDs in Milvus.
2. Apply the same Khmer word segmentation to passages and queries. Index the segmented text in PostgreSQL and return ranked passage IDs from keyword search.
3. Combine the vector and keyword rankings with Reciprocal Rank Fusion using the shared passage IDs.
4. Run the BGE reranker on the strongest candidates. Record results before and after reranking so you can measure its effect.

## 7. Run the final evaluation

Run the five-question pilot with Ollama and `qwen2.5:3b` available:

```powershell
python evaluation\run.py
```

The [pilot report](evaluation/results/pilot.json) records Hit@1 of 4/4, MRR of 1.000, reference evidence cited for 4/4 answerable questions, and correct abstention on the one unanswerable question. Exact match was 0/4 because it requires the reference wording after punctuation and Unicode normalization. Manual review counted two answers as correct. Review the generated answer alongside its reference and cited passage before judging correctness.

Compare paragraph-based and fixed-length character chunking using the same labeled excerpts. Keep chunks tied to their original PDF pages. Use a held-out set of questions to compare LLM-only, vector RAG, and hybrid RAG with the same LLM. Report Hit@5, Recall@5, MRR, and nDCG@5 for retrieval configurations. Review answer correctness, faithfulness to the evidence, citation accuracy, unsupported claims, and abstention on unanswerable questions.

### Combined pilot

The combined run uses seven reviewed passages and eight questions. The lexical backend ranked the reference evidence first for all seven answerable questions. Both runs cited the reference evidence on all seven and declined the out-of-scope question.

| Passages supplied to Qwen | Correct by manual review | Exact wording matches |
| --- | --- | --- |
| [Three](evaluation/results/combined-pilot.json) | 2/7 | 0/7 |
| [One](evaluation/results/combined-pilot-top1.json) | 5/7 | 2/7 |

With one passage, Qwen still repeated the reform number when asked about an institution and named the ministry when asked what it created. The comparison uses one document and a small pilot. Questions needing evidence from multiple passages still need a separate evaluation.

```powershell
python evaluation/run.py --passages data/pilot/passages.jsonl data/pilot/reviewed-ocr-passages.jsonl --questions evaluation/questions.jsonl evaluation/ocr-questions.jsonl --top-k 1 --output evaluation/results/combined-pilot-top1.json
```

## 8. Build the demo

Create a simple Streamlit page with a Khmer question box, a Khmer answer, and an expandable list of cited passages. A reviewer should be able to ask a question, open the cited PDF, and find the supporting excerpt. Show an insufficient-evidence message when appropriate.

**First milestone:** Run the dataset builder on one PDF, verify several passages, and write five pilot questions. Use those five questions to test the pipeline before setting up Milvus, PostgreSQL, or the demo.
