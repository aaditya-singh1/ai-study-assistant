from __future__ import annotations

import streamlit as st
from sentence_transformers import SentenceTransformer

from study_assistant.core import (
    Passage,
    PassageIndex,
    answer_question,
    chunk_pages,
    evaluate_retrieval,
    extract_pdf_pages,
    format_citation,
    summarize_passages,
)

st.set_page_config(
    page_title="StudyMate | AI Study Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the local embedding model…")
def load_encoder() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def build_corpus(files) -> tuple[list[Passage], list[Passage]]:
    pages: list[Passage] = []
    for uploaded_file in files:
        pages.extend(extract_pdf_pages(uploaded_file.getvalue(), uploaded_file.name))
    return pages, chunk_pages(pages)


def parse_eval_cases(raw: str) -> list[tuple[str, str]]:
    cases = []
    for line_number, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        question, separator, source = line.partition("|")
        if not separator or not question.strip() or not source.strip():
            raise ValueError(f"Line {line_number} must use: question | expected_filename")
        cases.append((question.strip(), source.strip()))
    return cases


st.title("📚 StudyMate")
st.caption("Ask questions about your lecture PDFs and get answers grounded in cited passages.")

with st.sidebar:
    st.header("Your documents")
    uploaded_files = st.file_uploader(
        "Upload searchable PDF lecture notes",
        type=["pdf"],
        accept_multiple_files=True,
        help="PDFs are processed in this session and are not saved to disk.",
    )
    st.info(
        "Embeddings run locally. Add an OpenAI-compatible API key in your environment "
        "for generated answers; without one, the app returns cited source excerpts."
    )

if not uploaded_files:
    st.markdown(
        """
        ### Get started
        1. Upload one or more searchable lecture PDFs in the sidebar.
        2. Ask a question or generate a concise study summary.
        3. Check every answer against its cited PDF page.

        Scanned/image-only PDFs need OCR before they can be used.
        """
    )
    st.stop()

file_signature = tuple((item.name, item.size) for item in uploaded_files)
if st.session_state.get("file_signature") != file_signature:
    try:
        with st.spinner("Reading PDFs and creating searchable passages…"):
            pages, passages = build_corpus(uploaded_files)
            encoder = load_encoder()
            index = PassageIndex(passages, encoder)
        st.session_state["pages"] = pages
        st.session_state["passages"] = passages
        st.session_state["index"] = index
        st.session_state["file_signature"] = file_signature
    except Exception as error:
        st.error(f"Could not process the uploaded PDFs: {error}")
        st.stop()

pages = st.session_state["pages"]
passages = st.session_state["passages"]
index = st.session_state["index"]

metric_columns = st.columns(3)
metric_columns[0].metric("Documents", len(uploaded_files))
metric_columns[1].metric("Readable pages", len(pages))
metric_columns[2].metric("Searchable passages", len(passages))

ask_tab, summary_tab, evaluation_tab = st.tabs(
    ["💬 Ask", "📝 Summarize", "📊 Evaluate retrieval"]
)

with ask_tab:
    question = st.text_input(
        "What would you like to understand?",
        placeholder="For example: How does backpropagation update the model weights?",
        key="question",
    )
    top_k = st.slider("Passages to retrieve", min_value=1, max_value=8, value=4)
    if st.button("Find an answer", type="primary", disabled=not question.strip()):
        try:
            results = index.search(question, top_k=top_k)
            answer, mode = answer_question(question, results)
            st.markdown("#### Answer")
            st.write(answer)
            st.caption(
                "Generated from retrieved passages"
                if mode == "llm"
                else "Extractive mode: configure an API key for a synthesized answer."
            )
            st.markdown("#### Sources")
            for passage, score in results:
                with st.expander(f"{format_citation(passage)} · similarity {score:.3f}"):
                    st.write(passage.text)
        except Exception as error:
            st.error(f"Could not answer the question: {error}")

with summary_tab:
    file_names = sorted({passage.source for passage in passages})
    selected_file = st.selectbox("Choose a PDF", file_names)
    if st.button("Summarize document", type="primary"):
        document_passages = [p for p in passages if p.source == selected_file]
        try:
            summary, mode = summarize_passages(document_passages)
            st.markdown("#### Study summary")
            st.write(summary)
            st.caption("AI-generated summary" if mode == "llm" else "Extractive summary")
        except Exception as error:
            st.error(f"Could not summarize the document: {error}")

with evaluation_tab:
    st.markdown(
        "Measure retrieval quality with questions whose correct source PDF you know. "
        "This evaluates source retrieval, not whether generated answers are factually correct."
    )
    st.code(
        "What is gradient descent? | lecture-1.pdf\n"
        "Explain the TCP handshake | networking-notes.pdf",
        language="text",
    )
    raw_cases = st.text_area(
        "One case per line: question | expected filename",
        placeholder="Question about a topic | notes.pdf",
    )
    eval_k = st.slider("Evaluate within top-k results", 1, 8, 4, key="eval_k")
    if st.button("Run retrieval evaluation", disabled=not raw_cases.strip()):
        try:
            cases = parse_eval_cases(raw_cases)
            metrics = evaluate_retrieval(index, cases, top_k=eval_k)
            left, middle, right = st.columns(3)
            left.metric("Test questions", metrics["cases"])
            middle.metric("Hit rate @ k", f'{metrics["hit_rate_at_k"]:.0%}')
            right.metric("Mean reciprocal rank", f'{metrics["mean_reciprocal_rank"]:.3f}')
        except ValueError as error:
            st.error(str(error))
