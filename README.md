# End-to-End RAG Chatbot

A Retrieval-Augmented Generation chatbot. Upload documents (PDF, TXT, MD, DOCX) and ask questions - answers are generated **only from your documents**, with sources shown.

## Pipeline

```
Upload -> Load text -> Chunk (overlap) -> Embed -> ChromaDB
Question -> Embed -> Semantic search (top-K, cosine) -> Prompt with context -> LLM (Groq) -> Answer + sources
```

| Stage | Tool |
|---|---|
| Document loading | pypdf, python-docx, plain text |
| Chunking | Custom recursive chunker (paragraph/sentence aware, configurable size & overlap) |
| Embeddings | all-MiniLM-L6-v2 (ChromaDB default embedding function, runs locally) |
| Vector database | ChromaDB (cosine similarity) |
| LLM | Groq API (Llama 3.1 / 3.3) |
| Interface | Streamlit chat UI |

The system prompt forces the LLM to answer only from the retrieved context; if the answer is not in the documents it replies "I couldn't find this in the uploaded documents."

## Run locally

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key_here      # Windows: set GROQ_API_KEY=your_key_here
streamlit run app.py
```

Get a free API key at https://console.groq.com. You can also paste the key in the sidebar.

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub.
2. Go to https://share.streamlit.io -> New app -> select repo, branch, `app.py`.
3. In Advanced settings -> Secrets add: `GROQ_API_KEY = "your_key_here"`
4. Deploy and submit the live link.

## Try it

Upload `sample_document.txt` and ask:
- "What is the attendance policy?"
- "How long is the program?"
- "Who won the FIFA World Cup 2022?" (should say it is not in the documents)

## Files

- `rag.py` - RAG pipeline (loading, chunking, embeddings, vector store, search, generation)
- `app.py` - Streamlit chatbot UI
- `requirements.txt`, `sample_document.txt`
