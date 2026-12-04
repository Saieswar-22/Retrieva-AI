# Retrieva AI
# Intelligent Hybrid Retrieval and Semantic Document Reasoning
import os
import re
import streamlit as st
from sentence_transformers import SentenceTransformer, CrossEncoder

from src.config import RAG_CONFIG
from src.rag_engine import RAGEngine

st.set_page_config(
    page_title="Retrieva AI",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model(model_name: str):
    return SentenceTransformer(model_name)


@st.cache_resource(show_spinner="Loading reranker...")
def load_reranker(model_name: str):
    return CrossEncoder(model_name)


def remove_inline_citations(answer):
    """Remove citation labels such as [Source 1] from displayed answers."""
    return re.sub(
        r"\s*\[Source\s+\d+\]",
        "",
        answer,
        flags=re.IGNORECASE,
    )


def render_sources(source_map, citation_report):
    if not source_map:
        st.info("No source passages were retrieved.")
        return

    cited = set(citation_report.get("valid_citations", []))
    invalid = set(citation_report.get("invalid_citations", []))

    # Keep this dropdown closed until the user clicks it.
    with st.expander(
        "Retrieved sources and page references",
        expanded=False,
    ):
        for source_id, details in source_map.items():
            number = source_id.replace("Source ", "")

            label = (
                f"{source_id} · {details['book']} · "
                f"pages {details['page_start']}–{details['page_end']}"
            )

            if number in cited:
                st.markdown(f"**{label}**  \n:green[cited in answer]")
            elif number in invalid:
                st.markdown(f"**{label}**")
            else:
                st.markdown(f"**{label}**")


def main():
    if "messages" not in st.session_state:
        st.session_state.messages = []

    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = None

    if "document_names" not in st.session_state:
        st.session_state.document_names = []

    st.title("Retrieva AI")
    st.subheader("Intelligent Hybrid Retrieval and Semantic Document Reasoning")

    st.caption(
    "Transform your PDF documents into searchable knowledge. "
    "Ask questions and receive context-aware answers powered by AI."
)

    with st.sidebar:
        st.header("Documents")

        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
        )

        api_key = st.text_input(
            "Gemini API key",
            value=os.getenv("GEMINI_API_KEY", ""),
            type="password",
            help="The key is used for Gemini answer generation. "
                 "Do not share it or commit it to GitHub.",
        )

        # OFF by default. Controls citations and retrieved-source display.
        show_sources = st.checkbox(
            "Show Sources",
            value=False,
            help="Enable this to display inline citations and retrieved PDF references.",
        )

        build_clicked = st.button(
            "Process PDFs and build search index",
            type="primary",
            use_container_width=True,
            disabled=not uploaded_files or not api_key.strip(),
        )

        if not api_key.strip():
            st.caption(
                "Add your Gemini API key to enable answer generation."
            )

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if build_clicked:
        try:
            with st.spinner(
                "Extracting PDFs, chunking text, embedding chunks, "
                "and building indexes..."
            ):
                embedding_model = load_embedding_model(
                    RAG_CONFIG["embedding_model"]
                )

                reranker = load_reranker(
                    RAG_CONFIG["reranker"]["model"]
                )

                engine = RAGEngine(
                    embedding_model=embedding_model,
                    reranker=reranker,
                    api_key=api_key.strip(),
                    config=RAG_CONFIG,
                )

                pdf_payloads = [
                    (file.name, file.getvalue())
                    for file in uploaded_files
                ]

                report = engine.build_index(pdf_payloads)

                st.session_state.rag_engine = engine
                st.session_state.document_names = [
                    name for name, _ in pdf_payloads
                ]
                st.session_state.messages = []

            st.success(
                f"Indexed {report['chunk_count']:,} chunks from "
                f"{report['pdf_count']} PDF(s)."
            )

            if report["extraction_errors"]:
                with st.expander("PDF extraction warnings"):
                    for error in report["extraction_errors"]:
                        st.warning(
                            f"{error['source']} · "
                            f"page {error.get('page')}: {error['error']}"
                        )

            if report["non_text_pages"]:
                st.info(
                    f"{report['non_text_pages']} page(s) had no "
                    "extractable text. The notebook identifies these "
                    "pages for inspection; OCR is not included yet."
                )

        except Exception as exc:
            st.error(f"Could not process the PDFs: {exc}")
            st.exception(exc)

    engine = st.session_state.rag_engine

    if engine is None:
        st.info(
            "Upload your PDFs in the sidebar, enter your Gemini API key, "
            "and select **Process PDFs and build search index**."
        )

        st.markdown(
            """
            **Powered by an Intelligent Hybrid Retrieval Pipeline**

            - `all-MiniLM-L6-v2` embeddings
            - FAISS semantic retrieval + BM25 keyword retrieval
            - Query expansion and Reciprocal Rank Fusion (RRF)
            - `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking
            - Gemini answer generation with `[Source N]` citations
            """
        )
        return

    st.caption(
        "Loaded documents: "
        + ", ".join(st.session_state.document_names)
    )

    # Display previous conversation messages.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            answer = message["content"]

            if message["role"] == "assistant" and not show_sources:
                answer = remove_inline_citations(answer)

            st.markdown(answer)

            # Show retrieved sources only when the checkbox is enabled.
            if (
                message["role"] == "assistant"
                and show_sources
                and message.get("source_map")
            ):
                render_sources(
                    message["source_map"],
                    message.get("citation_report", {}),
                )

    question = st.chat_input(
        "Ask a question about your PDFs..."
    )

    if question:
        st.session_state.messages.append({
            "role": "user",
            "content": question,
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner(
                "Searching your PDFs and generating an answer..."
            ):
                try:
                    result = engine.ask_question(question)

                    original_answer = result["answer"]

                    # Display citations only when Show Sources is enabled.
                    if show_sources:
                        st.markdown(original_answer)
                    else:
                        st.markdown(
                            remove_inline_citations(original_answer)
                        )

                    # Retrieved sources are optional.
                    if show_sources:
                        render_sources(
                            result["source_map"],
                            result["citation_report"],
                        )

                        if result["citation_report"]["invalid_citations"]:
                            st.warning(
                                "The answer contains citation IDs "
                                "that do not match the retrieved sources."
                            )

                    # Store the original answer and source information.
                    # This allows the checkbox to work for old messages too.
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": original_answer,
                        "source_map": result["source_map"],
                        "citation_report": result["citation_report"],
                    })

                except Exception as exc:
                    error_text = (
                        f"Sorry, I couldn't answer that question: {exc}"
                    )

                    st.error(error_text)

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_text,
                    })


if __name__ == "__main__":
    main()
