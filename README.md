# Local RAG Lab

Build a retrieval-augmented generation (RAG) pipeline in one Python script. Start with dense search and add BM25, rank fusion, cross-encoder reranking, parent-document context, title embeddings, and a single corrective retrieval retry. 

## Project layout

```
starter_rag/
├── rag_lab.py         # Loading, retrieval, reranking, grading, and generation
├── requirements.txt   # Python dependencies
├── data/              # Your local .md and .txt files (create if missing)
└── README.md
```

## Quick start (Windows PowerShell)

Install Python 3.10+ and Ollama. From the directory containing rag_lab.py, run:

```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
```

If you already have the virtual environment active, skip the first two commands. The Python dependencies are numpy, sentence-transformers, rank-bm25, and ollama. Use a current Ollama application and Python client that support JSON-schema structured outputs. If the Ollama service is not already running, start ollama serve in a separate terminal. The first run downloads the embedding model (sentence-transformers/all-MiniLM-L6-v2) and reranker (cross-encoder/ms-marco-MiniLM-L-6-v2) if they are not cached. Inference runs locally after the models are available.

If data/ is missing or empty, create a small document you can safely share
