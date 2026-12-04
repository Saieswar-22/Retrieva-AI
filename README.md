# PDF RAG Chatbot

A Streamlit PDF question-answering application based on the implementation in `RAG_backup.ipynb`.

## RAG pipeline retained from the notebook

- PDF text extraction with PyMuPDF (`page.get_text("dict", sort=True)`)
- Paragraph/list-aware content segmentation
- Sentence-aware adaptive chunking
- `all-MiniLM-L6-v2` embeddings
- FAISS inner-product search over normalized embeddings
- BM25 keyword retrieval
- Query expansion
- Reciprocal Rank Fusion (RRF)
- `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking
- Gemini answer generation
- `[Source N]` citation validation with PDF filename and page ranges

## Requirements

- Python 3.10 or newer (Python 3.12 is suitable)
- A Gemini API key with access to the configured model
- Internet access the first time the embedding and reranker models are loaded

## Run locally

```bash
python -m venv .venv
```

Activate the environment, then:

```bash
pip install -r requirements.txt
```

Set your Gemini key in the environment:

**Windows PowerShell**
```powershell
$env:GEMINI_API_KEY="your-key"
streamlit run app.py
```

**macOS / Linux**
```bash
export GEMINI_API_KEY="your-key"
streamlit run app.py
```

You can also enter the key in the app's sidebar. Never commit API keys or `.env` files.

## Use

1. Start the app with `streamlit run app.py`.
2. Upload one or more PDFs in the sidebar.
3. Enter your Gemini API key.
4. Select **Process PDFs and build search index**.
5. Ask questions in the chat input.
6. Expand the source panel to inspect cited PDF names and page ranges.

## Important current limitations

- The notebook's empty/image-only page diagnostics are retained as warnings, but OCR is not implemented.
- The current app builds the vector and BM25 indexes in memory when PDFs are processed. It does not yet persist/reload the indexes between app sessions.
- The notebook's retrieval metric functions are included in `src/evaluation.py`; the notebook's manually curated evaluation question/ground-truth dataset still needs to be moved into a separate evaluation dataset before automated regression testing.
- Citation validation checks whether a citation ID exists in the retrieved source map. It does not prove that the cited passage semantically supports every claim.

## Project structure

```text
pdf-rag-chatbot/
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
├── artifacts/
└── src/
    ├── __init__.py
    ├── config.py
    ├── pdf_processing.py
    ├── rag_engine.py
    └── evaluation.py
```

## Source-of-truth note

This is an application-oriented extraction of the final pipeline in `RAG_backup.ipynb`. The app uses the notebook's final configuration and retrieval stages. The notebook contains exploratory and repeated definitions; this project consolidates the selected final path into modules. Validate outputs against your notebook evaluation questions before treating the app as equivalent.
