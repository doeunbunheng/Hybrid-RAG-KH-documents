"""Streamlit dashboard for saved retrieval and answer evaluations."""

import json
import sys
from collections import Counter
from pathlib import Path

import streamlit as st

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE))
from validate_dataset import dataset


RETRIEVAL_LABELS = {
    "lexical": "Lexical",
    "bge-ollama": "BGE-M3",
    "hybrid": "Hybrid",
    "hybrid-rerank": "Hybrid + BGE reranker",
}
RETRIEVAL_FIELDS = (
    ("hit@1", "Hit@1"),
    ("hit@5", "Hit@5"),
    ("recall@5", "Recall@5"),
    ("mrr", "MRR"),
    ("ndcg@5", "nDCG@5"),
    ("all_evidence@2", "All evidence in top 2"),
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data
def load_reports():
    passages, questions = dataset()
    final = read_json(RESULTS / "final-comparison.json")
    extract_qwen = read_json(RESULTS / "extract-hybrid-qwen2.5-3b.json")
    extract_gemma = read_json(RESULTS / "extract-hybrid-gemma4-e2b.json")
    return passages, questions, final, extract_qwen, extract_gemma


def percent(value):
    return f"{100 * value:.1f}%"


def answer_rows(final, extract_qwen, extract_gemma):
    return [
        ("Original Qwen generation", final["generation"]["hybrid"]["metrics"]),
        ("Qwen sentence selection", extract_qwen["metrics"]),
        ("Gemma sentence selection", extract_gemma["metrics"]),
    ]


def output_by_id(run, questions):
    outputs = run["outputs"]
    if outputs and "question_id" in outputs[0]:
        return {row["question_id"]: row for row in outputs}
    if len(outputs) != len(questions):
        raise ValueError("Evaluation outputs do not align with the question split")
    return {question["question_id"]: row for question, row in zip(questions, outputs)}


st.set_page_config(
    page_title="Khmer RAG evaluation dashboard",
    page_icon=":material/analytics:",
    layout="wide",
)

try:
    passages, questions, final, extract_qwen, extract_gemma = load_reports()
except (OSError, ValueError, KeyError) as error:
    st.error(f"Could not load evaluation results: {error}")
    st.stop()

lookup = {passage["passage_id"]: passage for passage in passages}
by_id = {question["question_id"]: question for question in questions}
question_index = {question["question_id"]: index for index, question in enumerate(questions)}
runs = {
    "original": output_by_id(final["generation"]["hybrid"], questions),
    "qwen": output_by_id(extract_qwen, questions),
    "gemma": output_by_id(extract_gemma, questions),
}
answerable_count = sum(bool(q["answerable"]) for q in questions)
unsupported_count = len(questions) - answerable_count

st.title("Khmer education policy RAG evaluation")
st.caption(
    "Saved development results for 50 questions over 24 reviewed passages. "
    "Metrics are not a substitute for Khmer factual review."
)

overview = st.columns(5)
overview[0].metric("Questions", len(questions))
overview[1].metric("Answerable", answerable_count)
overview[2].metric("Multi-evidence", sum(len(q["evidence"]) == 2 for q in questions))
overview[3].metric("Unsupported", unsupported_count)
overview[4].metric(
    "Gemma required sources cited",
    f"{extract_gemma['metrics']['all_gold_cited']}/{answerable_count}",
)

retrieval_tab, answer_tab, review_tab = st.tabs(
    ["Retrieval comparison", "Answer pipelines", "Question review"]
)

with retrieval_tab:
    st.subheader("Retrieval quality by method")
    retrieval_table = []
    for method, label in RETRIEVAL_LABELS.items():
        run = final["retrieval"][method]
        retrieval_table.append({
            "Method": label,
            **{column: percent(run["metrics"][field]) for field, column in RETRIEVAL_FIELDS},
            "Batch seconds": run["batch_seconds"],
        })
    st.dataframe(retrieval_table, hide_index=True)
    st.caption("All values except batch time are percentages. Raw rankings are unchanged by answer-context selection.")

    chart_metrics = ("hit@1", "mrr", "ndcg@5", "all_evidence@2")
    st.subheader("Ranking metrics")
    st.bar_chart(
        [
            {
                "Method": label,
                **{column: final["retrieval"][method]["metrics"][field]
                   for field, column in RETRIEVAL_FIELDS if field in chart_metrics},
            }
            for method, label in RETRIEVAL_LABELS.items()
        ],
        x="Method",
        y=[column for field, column in RETRIEVAL_FIELDS if field in chart_metrics],
    )

    st.subheader("Question types")
    counts = Counter(question["question_type"] for question in questions)
    st.bar_chart([{"Type": name, "Questions": count} for name, count in sorted(counts.items())],
                 x="Type", y="Questions")

with answer_tab:
    st.subheader("Answer pipeline comparison")
    pipelines = answer_rows(final, extract_qwen, extract_gemma)
    st.dataframe([
        {
            "Pipeline": label,
            "Required sources cited /40": metrics["all_gold_cited"],
            "False refusals /40": metrics["false_abstentions"],
            "Correct refusals /10": metrics["correct_abstentions"],
            "Unsupported answers /10": metrics["unsupported_answers"],
            "Numeric coverage /10": metrics["numeric_coverage"],
            "Character F1": metrics["char_f1"],
            "Mean seconds": metrics["mean_generation_seconds"],
        }
        for label, metrics in pipelines
    ], hide_index=True)

    st.subheader("Grounding and refusal outcomes")
    st.bar_chart([
        {
            "Pipeline": label,
            "Required sources cited": metrics["all_gold_cited"],
            "Correct refusals": metrics["correct_abstentions"],
            "False refusals": metrics["false_abstentions"],
            "Unsupported answers": metrics["unsupported_answers"],
        }
        for label, metrics in pipelines
    ], x="Pipeline", y=[
        "Required sources cited", "Correct refusals", "False refusals", "Unsupported answers"
    ])

    st.subheader("Mean generation time (seconds)")
    st.bar_chart([
        {"Pipeline": label, "Mean seconds": metrics["mean_generation_seconds"]}
        for label, metrics in pipelines
    ], x="Pipeline", y="Mean seconds")

    st.caption(
        "Original Qwen output and both sentence selectors use the same frozen hybrid rankings. "
        "Sentence selectors resolve explicitly named numbered reforms with select_context()."
    )

with review_tab:
    question_id = st.selectbox(
        "Question",
        options=[question["question_id"] for question in questions],
        format_func=lambda ident: f"{ident} — {by_id[ident]['question_type']}",
        key="review-question",
    )
    question = by_id[question_id]
    index = question_index[question_id]
    required = {item["passage_id"] for item in question["evidence"]}

    st.markdown(f"**Question:** {question['question']}")
    detail = st.columns(3)
    detail[0].metric("Type", question["question_type"])
    detail[1].metric("Answerable", "Yes" if question["answerable"] else "No")
    detail[2].metric("Required passages", len(required))

    if question["reference_answer"]:
        st.markdown(f"**Reference answer:** {question['reference_answer']}")
    if question["evidence"]:
        with st.expander("Expected evidence"):
            for item in question["evidence"]:
                passage = lookup[item["passage_id"]]
                st.markdown(f"- `{item['passage_id']}` — PDF page {item['pdf_page']}")
                st.caption(item["supporting_excerpt"])
                st.caption(f"Full passage: {passage['text'][:450]}")

    st.subheader("Retrieval ranks of expected passages")
    rank_rows = []
    for method, label in RETRIEVAL_LABELS.items():
        ranked_ids = final["retrieval"][method]["ranked_ids"][index]
        ranks = [ranked_ids.index(pid) + 1 if pid in ranked_ids else None for pid in sorted(required)]
        rank_rows.append({
            "Method": label,
            "Expected passage ranks": ", ".join(str(rank) if rank else "missing" for rank in ranks)
            if ranks else "—",
            "Top result": f"PDF page {lookup[ranked_ids[0]]['pdf_page']}",
            "Evidence in top 2": "Yes" if required and required <= set(ranked_ids[:2]) else "No",
        })
    st.dataframe(rank_rows, hide_index=True)

    st.subheader("Saved answers")
    for key, label in (
        ("gemma", "Gemma sentence selection"),
        ("qwen", "Qwen sentence selection"),
        ("original", "Original Qwen generation"),
    ):
        output = runs[key][question_id]
        cited = set(output["citations"])
        with st.container(border=True):
            st.markdown(f"**{label}**")
            if question["answerable"]:
                met = required <= cited
                st.caption(
                    f"Required sources cited: {'Yes' if met else 'No'} "
                    f"({len(required & cited)}/{len(required)}) · "
                    f"Abstained: {'Yes' if output['abstained'] else 'No'} · "
                    f"Seconds: {output['seconds']}"
                )
            else:
                st.caption(
                    f"Abstained: {'Yes' if output['abstained'] else 'No'} · "
                    f"Seconds: {output['seconds']}"
                )
            rendered = output["answer"].replace("\n", "  \n")
            st.markdown(rendered)
            if output["citations"]:
                with st.expander(f"Citations ({len(output['citations'])})"):
                    for passage_id in output["citations"]:
                        passage = lookup.get(passage_id)
                        if passage is None:
                            st.markdown(f"- `{passage_id}` (passage not in corpus)")
                        else:
                            st.markdown(
                                f"- `{passage_id}` — {passage['document_title']}, "
                                f"PDF page {passage['pdf_page']}"
                            )
                            st.caption(passage["text"])
