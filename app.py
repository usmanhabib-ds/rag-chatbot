"""
app.py - Streamlit chatbot UI for the RAG pipeline
Run:  streamlit run app.py
"""

import os
import streamlit as st

from rag import VectorStore, generate_answer, SUPPORTED_TYPES

st.set_page_config(page_title="RAG Chatbot", page_icon="📚", layout="wide")

# ---------------------------------------------------------------- session state
if "store" not in st.session_state:
    st.session_state.store = VectorStore()
if "messages" not in st.session_state:
    st.session_state.messages = []
if "files" not in st.session_state:
    st.session_state.files = {}  # filename -> number of chunks

store: VectorStore = st.session_state.store


def get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "")
    try:
        key = key or st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        pass
    return key


# ---------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("📚 RAG Chatbot")
    st.caption("Upload documents, then ask questions. Answers come from your documents only.")

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Groq API key", type="password",
                                help="Free key from console.groq.com")

    model = st.selectbox("LLM model", ["llama-3.1-8b-instant", "llama-3.3-70b-versatile"])

    st.subheader("Documents")
    uploaded = st.file_uploader("Upload PDF / TXT / MD / DOCX",
                                type=SUPPORTED_TYPES, accept_multiple_files=True)

    with st.expander("Chunking & retrieval settings"):
        chunk_size = st.slider("Chunk size (characters)", 300, 2000, 800, 100)
        overlap = st.slider("Chunk overlap", 0, 400, 150, 25)
        top_k = st.slider("Top-K chunks to retrieve", 1, 8, 4)

    if uploaded:
        for f in uploaded:
            if f.name not in st.session_state.files:
                with st.spinner(f"Processing {f.name}..."):
                    try:
                        n = store.add_document(f.name, f.getvalue(), chunk_size, overlap)
                        st.session_state.files[f.name] = n
                    except Exception as e:
                        st.error(f"{f.name}: {e}")

    if st.session_state.files:
        st.markdown("**Indexed files**")
        for name, n in st.session_state.files.items():
            st.write(f"• {name} — {n} chunks")
        st.caption(f"Total chunks in vector DB: {store.count()}")

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ------------------------------------------------------------------------- chat
st.header("Chat with your documents")

if not st.session_state.files:
    st.info("👈 Upload at least one document from the sidebar to get started.")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Sources used"):
                for s in m["sources"]:
                    loc = s["source"] + (f" (page {s['page']})" if s["page"] else "")
                    st.markdown(f"**{loc}** — similarity {s['score']}")
                    st.caption(s["text"])

question = st.chat_input("Ask a question about your documents...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer, sources = "Please enter your Groq API key in the sidebar.", []
            st.warning(answer)
        elif not st.session_state.files:
            answer, sources = "Please upload a document first.", []
            st.warning(answer)
        else:
            with st.spinner("Searching documents and generating answer..."):
                chunks = store.search(question, k=top_k)           # semantic search
                history = [{"role": m["role"], "content": m["content"]}
                           for m in st.session_state.messages[:-1]]
                try:
                    answer = generate_answer(question, chunks, api_key, model, history)
                except Exception as e:
                    answer = f"LLM error: {e}"
            sources = [c.__dict__ for c in chunks]
            st.markdown(answer)
            if sources:
                with st.expander("Sources used"):
                    for s in sources:
                        loc = s["source"] + (f" (page {s['page']})" if s["page"] else "")
                        st.markdown(f"**{loc}** — similarity {s['score']}")
                        st.caption(s["text"])

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
