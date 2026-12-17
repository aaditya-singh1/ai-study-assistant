# StudyMate — AI Study Assistant for Lecture PDFs

StudyMate is a small, explainable Retrieval-Augmented Generation (RAG) project for
students. Upload searchable lecture PDFs, ask questions grounded in those notes,
inspect page-level citations, summarize a document, and measure retrieval quality
with a simple Hit Rate@k / Mean Reciprocal Rank (MRR) evaluation.

## What it demonstrates

- PDF text extraction with page metadata using `pypdf`
- Overlapping text chunking that preserves source and page citations
- Dense semantic retrieval using the local `all-MiniLM-L6-v2` sentence embedding model
- Grounded question answering through an OpenAI-compatible chat-completions API
- A cited extractive fallback when no API key is configured
- Document summaries and a user-defined retrieval evaluation set
- A Streamlit interface and focused unit tests that do not download an ML model

> **Limitations:** The app handles text-based PDFs, not scanned images. OCR is a
> useful extension. Similarity scores are retrieval signals, not answer-confidence
> probabilities. Always verify important answers against the cited source pages.

## Run locally

Python 3.10 or 3.11 is recommended.

```bash
git clone https://github.com/aaditya-singh1/ai-study-assistant.git
cd ai-study-assistant
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies and launch:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the sentence-transformers model. Upload one or more
searchable PDFs from the sidebar after the page opens.

### Enable generated answers

Without a key, StudyMate returns the highest-ranked cited passages and an
extractive summary. To use an OpenAI-compatible chat-completions service, set:

```bash
export OPENAI_API_KEY="your-key"
export OPENAI_BASE_URL="https://api.openai.com/v1"  # optional
export OPENAI_MODEL="gpt-4o-mini"                   # optional
```

In PowerShell, use `$env:OPENAI_API_KEY="your-key"`. Never commit a real key:
`.env` and Streamlit secrets are ignored by Git.

## Run tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use a deterministic fake encoder, so they do not need a model download
or an API key.

## How it works

1. The app extracts text from each uploaded PDF page and keeps its filename/page.
2. Pages are split into overlapping passages so chunk boundaries lose less context.
3. Sentence-transformers creates normalized embeddings locally in memory.
4. A question is embedded and ranked by cosine similarity (dot product for normalized vectors).
5. The top passages become the answer context. The LLM is instructed to use only
   those passages and cite their page labels.
6. The evaluation tab checks whether a manually specified expected filename appears
   in the top-k retrieved passages and reports Hit Rate@k and MRR.

PDFs and embeddings are held only in Streamlit session memory; the app does not
write uploaded documents to disk or store chat history.

## Suggested project evaluation

Create 10–20 question/source pairs from your own lecture PDFs and enter them in the
evaluation tab, one per line:

```text
What is overfitting? | machine-learning.pdf
Explain the three-way handshake | networks.pdf
```

Compare Hit Rate@k at different values of k, then discuss examples where retrieval
misses the expected source. For a stronger study, evaluate multiple chunk sizes,
overlap settings, and embedding models on the same questions. Report the dataset,
settings, and limitations alongside the results.

## Suggested final-year presentation

1. **Problem:** Students search across long notes and need traceable answers.
2. **Method:** Explain chunking, embeddings, retrieval, grounded generation, and citations.
3. **Demo:** Upload notes, ask a question, inspect evidence, summarize, run evaluation.
4. **Results:** Show retrieval metrics on your own small question set and analyze errors.
5. **Future work:** OCR, persistent vector storage, multilingual embeddings, access control,
   answer-quality evaluation, and support for DOCX/PPTX.

## Repository layout

```text
app.py                    Streamlit UI
study_assistant/core.py   PDF, chunking, retrieval, answering, evaluation
tests/test_core.py        Model-free unit tests
requirements.txt          Runtime dependencies
```
