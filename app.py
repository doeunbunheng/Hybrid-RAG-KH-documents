"""Streamlit demo for Khmer questions about Cambodian education policy."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from answer import ABSTAIN, generate
from retrieve import rank, read_jsonl, select_context

MODEL = "gemma4:e2b"
TOP_K = 2
PASSAGE_FILES = [
    ROOT / "data/pilot/passages.jsonl",
    ROOT / "data/pilot/reviewed-ocr-passages.jsonl",
]
EXPANSION_FILE = ROOT / "data/pilot/reviewed-page-12-passages.jsonl"
EXAMPLES = [
    "តើកំណែទម្រង់ទី៥ ផ្តោតលើការងារអ្វី?",
    "តើកំណែទម្រង់ទី១៣ និយាយអំពីការអប់រំប្រភេទណា?",
    "តើកំណែទម្រង់ទី១៤ បានបង្កើតសាលារៀនជំនាន់ថ្មីសរុបចំនួនប៉ុន្មាន?",
    "តើអត្រាគង់វង្សនៃការសិក្សានៅបឋមសិក្សាបានកើនឡើងពីប៉ុន្មានទៅប៉ុន្មាន?",
    "តើថវិការដ្ឋាភិបាលដែលបានផ្តល់ឱ្យវិស័យអប់រំក្នុងឆ្នាំ២០២២ មានប៉ុន្មានភាគរយនៃផលិតផលក្នុងស្រុកសរុប?",
]

st.set_page_config(
    page_title="Khmer education policy Q&A",
    page_icon=":material/school:",
    layout="centered",
)


@st.cache_data
def load_passages():
    return [record for path in PASSAGE_FILES for record in read_jsonl(path)]


@st.cache_data
def load_expansions():
    return {
        record["parent_passage_id"]: record
        for record in read_jsonl(EXPANSION_FILE)
    }


def expand(passage):
    return load_expansions().get(passage["passage_id"], passage)


def clear_answer():
    st.session_state.pop("result", None)


def ask(question, backend="lexical", model=MODEL):
    passages = load_passages()
    results = rank(passages, [question], backend)[0]
    retrieved = [expand(passage) for passage in select_context(question, results, TOP_K)]
    answer, sources = generate(model, question, retrieved)
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_count": len(retrieved),
        "abstained": answer == ABSTAIN and not sources,
    }


st.title("Khmer education policy Q&A")
passages = load_passages()
st.caption(
    "Ask about the Cambodian Education Strategic Plan 2024–2028. "
    f"The demo searches {len(passages)} reviewed pilot passages and cites the evidence it uses."
)
with st.sidebar:
    st.subheader("Demo details")
    st.markdown(f"**Corpus:** {len(passages)} reviewed passages")
    st.markdown("**Page-12 context:** full reviewed descriptions")
    method = st.segmented_control(
        "Retrieval method", ["Lexical", "BGE-M3", "Hybrid"], default="Lexical", required=True,
        key="retrieval", on_change=clear_answer,
    )
    backend = {"Lexical": "lexical", "BGE-M3": "bge-ollama", "Hybrid": "hybrid"}[method]
    st.caption({
        "Lexical": "Character trigram search",
        "BGE-M3": "Local vector search via Ollama",
        "Hybrid": "Lexical + BGE-M3 score fusion",
    }[method])
    st.markdown(f"**Passages supplied to the model:** {TOP_K}")
    model = st.segmented_control(
        "Evidence selector", [MODEL, "qwen2.5:3b"], default=MODEL, required=True,
        key="selector", on_change=clear_answer,
    )
    st.caption("Answers quote the selected Khmer sentences. Check the cited context below.")
    st.caption("Scope: Education Strategic Plan 2024–2028, selected PDF pages 7–42.")
    with st.expander("Example questions"):
        for example in EXAMPLES:
            st.markdown(f"- {example}")
    st.caption("Ask an unrelated question to see the insufficient-evidence response.")

with st.form("question_form"):
    question = st.text_input(
        "Khmer question",
        placeholder="សួរអំពីគោលនយោបាយអប់រំ…",
        key="question",
    )
    submitted = st.form_submit_button(
        "Ask",
        icon=":material/search:",
        type="primary",
        width="stretch",
        key="ask",
    )

if submitted:
    if not question.strip():
        st.warning("Enter a Khmer question before asking.", icon=":material/edit:")
    else:
        with st.spinner("Generating answer…"):
            try:
                st.session_state.result = ask(question.strip(), backend, model)
            except (ImportError, OSError, ValueError, KeyError) as error:
                st.session_state.result = None
                st.error(
                    f"Could not generate an answer: {error}",
                    title="Answer generation failed",
                )

result = st.session_state.get("result")
if result is not None:
    st.subheader("Answer")
    if result["abstained"]:
        st.warning(ABSTAIN, icon=":material/search_off:")
        st.caption(
            "The reviewed passages do not provide enough evidence to answer this question."
        )
    else:
        with st.container(border=True):
            st.markdown(result["answer"])

    if result["sources"]:
        st.subheader("Cited passages")
        for index, passage in enumerate(result["sources"], 1):
            with st.expander(
                f"[{index}] {passage['document_title']} — PDF page {passage['pdf_page']}"
            ):
                st.markdown(passage["text"])
                st.caption(
                    f"PDF page {passage['pdf_page']} · {passage['document_title']}"
                )
                st.link_button(
                    "Open source PDF",
                    passage["source_url"],
                    icon=":material/open_in_new:",
                )
        retrieved = result["retrieved_count"]
        cited = len(result["sources"])
        st.caption(
            f"Retrieved {retrieved} passage{'s' if retrieved != 1 else ''}; "
            f"cited {cited}."
        )
    elif not result["abstained"]:
        st.caption(
            f"Retrieved {result['retrieved_count']} passage"
            f"{'s' if result['retrieved_count'] != 1 else ''}; "
            "no citation passed validation."
        )
