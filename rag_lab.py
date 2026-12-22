"""A tiny local RAG lab: load text files, retrieve relevant chunks, ask Ollama."""

from pathlib import Path
import sys
import json
import numpy as np
import ollama
from sentence_transformers import SentenceTransformer

import re
from rank_bm25 import BM25Okapi

from sentence_transformers import CrossEncoder

# Paths and model names are kept at the top so you can change them easily.
DATA_DIR = Path(__file__).parent / "data"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL = "qwen2.5:3b"
RERANKING_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def chunk_text(text: str, words_per_chunk: int = 120, overlap: int = 20) -> list[str]:
    """Split text into word-based chunks, keeping a little context overlap."""
    words = text.split()
    step = words_per_chunk - overlap
    chunks = []

    for start in range(0, len(words), step):
        chunk_words = words[start : start + words_per_chunk]
        if not chunk_words:
            break
        chunks.append(" ".join(chunk_words))

    return chunks

def extract_title(text: str, fallback: str) -> str:
    """Use the first Markdown H1 as the title, or fall back to the filename."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("# "):
            return line[2:].strip()

    return fallback.replace("_", " ")


def load_documents(data_dir: Path) -> list[dict[str, str | int]]:
    """Read .txt and .md files, then return one record per text chunk."""
    if not data_dir.exists():
        raise FileNotFoundError(f"Document folder does not exist: {data_dir}")

    records = []
    files = sorted(list(data_dir.glob("*.txt")) + list(data_dir.glob("*.md")))

    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        title = extract_title(text, file_path.stem)
        for chunk_number, chunk in enumerate(chunk_text(text)):
            records.append(
                {
                    "text": chunk,
                    "source": file_path.name,
                    "chunk_number": chunk_number,
                    "parent_id": file_path.name,
                    "parent_text": text,
                    "title": title,
                    "title_text": f"{title}. Source: {file_path.name}",
                }
            )


    if not records:
        raise ValueError(f"No .txt or .md documents with text found in {data_dir}")

    return records

def tokenize(text: str) -> list[str]:
    """Lowercase text and split it into word-like tokens."""
    return re.findall(r"\b[\w'-]+\b", text.lower())


def build_bm25_index(records: list[dict[str, str | int]]) -> BM25Okapi:
    """Create a BM25 keyword-search index from the document chunks."""
    tokenized_chunks = [
        tokenize(str(record["text"]))
        for record in records
    ]
    return BM25Okapi(tokenized_chunks)

def retrieve_by_title(question: str, records: list[dict[str, str | int]], model: SentenceTransformer, top_k: int = 10) -> list[dict[str, str | int | float]]:
    """Rank Chunks using enbaddings of their title representations."""
    title_texts = [str(record["title_text"]) for record in records]
    title_vectors = model.encode(title_texts, normalize_embeddings=True)
    question_vector = model.encode([question], normalize_embeddings=True)[0]
    scores = np.dot(title_vectors, question_vector)
    best_indices = np.argsort(scores)[::-1][:top_k]
    results = []
    for index in best_indices:
        result = dict(records[int(index)])
        result["title_score"] = float(scores[index])
        results.append(result)
    return results

def retrieve_bm25(
    question: str,
    records: list[dict[str, str | int]],
    bm25_index: BM25Okapi,
    top_k: int = 3,
) -> list[dict[str, str | int | float]]:
    """Return the chunks with the strongest BM25 keyword matches."""
    scores = bm25_index.get_scores(tokenize(question))
    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for index in best_indices:
        result = dict(records[int(index)])
        result["bm25_score"] = float(scores[index])
        results.append(result)

    return results

def fuse_with_rrf(
    dense_results: list[dict[str, str | int | float]],
    bm25_results: list[dict[str, str | int | float]],
    top_k: int = 3,
    rrf_constant: int = 60,
    title_results: list[dict[str, str | int | float]] | None = None
) -> list[dict[str, str | int | float]]:
    """Fuse dense and BM25 rankings using Reciprocal Rank Fusion."""
    fused = {}

    rankings = [dense_results, bm25_results]
    if title_results is not None:
        rankings.append(title_results)

    for ranked_results in rankings:
        for rank, result in enumerate(ranked_results, start=1):
            chunk_id = (result["source"], result["chunk_number"])

            if chunk_id not in fused:
                fused[chunk_id] = dict(result)
                fused[chunk_id]["rrf_score"] = 0.0

            fused[chunk_id]["rrf_score"] += 1.0 / (rrf_constant + rank)

            if "score" in result:  # score is the field from your dense retrieve()
                fused[chunk_id]["dense_score"] = float(result["score"])
                fused[chunk_id].pop("score", None)

            if "bm25_score" in result:
                fused[chunk_id]["bm25_score"] = float(result["bm25_score"])

            if "title_score" in result:
                fused[chunk_id]["title_score"] = float(result["title_score"])

    return sorted(
        fused.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )[:top_k]


def rerank(
    question: str,
    candidates: list[dict[str, str | int | float]],
    reranker: CrossEncoder,
    top_k: int = 3,
) -> list[dict[str, str | int | float]]:
    """Reorder candidate chunks by cross-encoder relevance score."""
    pairs = [
        (question, 
         f"Document title: {candidate.get('title', '')}\n"
         f"Passage: {candidate['text']}")
        for candidate in candidates
    ]
    scores = reranker.predict(pairs)

    reranked = []
    for candidate, score in zip(candidates, scores):
        result = dict(candidate)
        result["rerank_score"] = float(score)
        reranked.append(result)

    return sorted(
        reranked,
        key=lambda result: result["rerank_score"],
        reverse=True,
    )[:top_k]


def retrieve(question: str, records: list[dict[str, str | int]], model: SentenceTransformer, top_k: int = 3) -> list[dict[str, str | int | float]]:
    """Embed the question and chunks; cosine similarity ranks the best chunks."""
    chunk_texts = [str(record["text"]) for record in records]
    chunk_vectors = model.encode(chunk_texts, normalize_embeddings=True)
    question_vector = model.encode([question], normalize_embeddings=True)[0]

    # Normalized vectors make the dot product equal cosine similarity.
    scores = np.dot(chunk_vectors, question_vector)
    best_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for index in best_indices:
        result = dict(records[int(index)])
        result["score"] = float(scores[index])
        results.append(result)

    return results


def build_prompt(
    question: str,
    results: list[dict[str, str | int | float]],
) -> str:
    """Use each retrieved chunk's parent document once as answer context."""
    evidence_sections = []
    seen_parent_ids = set()

    for citation_number, result in enumerate(results, start=1):
        parent_id = str(result["parent_id"])

        if parent_id in seen_parent_ids:
            continue

        seen_parent_ids.add(parent_id)
        evidence_sections.append(
            f"[{citation_number}] Source: {result['source']}\n"
            f"Parent context:\n{result['parent_text']}"
        )

    evidence = "\n\n".join(evidence_sections)
    return f"""Answer the question using only the evidence below.
If the evidence does not contain the answer, say: I could not find that in the documents.
Cite claims with the evidence number, for example [1].

Evidence:
{evidence}

Question: {question}
Answer:"""

def evidence_is_sufficient(
    question: str,
    results: list[dict[str, str | int | float]],
) -> bool:
    """Check whether retrieved parent context supports the question."""
    if not results:
        return False

    evidence_sections = []
    seen_parent_ids = set()

    for result in results:
        parent_id = str(result.get("parent_id", result["source"]))
        if parent_id in seen_parent_ids:
            continue
        seen_parent_ids.add(parent_id)

        passage = str(result.get("parent_text") or result["text"])
        evidence_sections.append(
            f"Source: {result['source']}\n"
            f"Title: {result.get('title', '')}\n"
            f"Evidence: {passage}"
        )

    evidence = "\n\n".join(evidence_sections)

    verdict_schema = {
        "type": "object",
        "properties": {
            "verdict": {
                "type": "string",
                "enum": ["SUPPORTED", "INSUFFICIENT"],
            },
            "quote": {"type": "string"},
        },
        "required": ["verdict", "quote"],
    }

    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                   "Classify as SUPPORTED only if the evidence directly answers the question. "
                    "If SUPPORTED, provide a short exact quote from the supplied evidence that "
                    "supports the answer. If INSUFFICIENT, set quote to an empty string. "
                    "Do not use prior knowledge."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nEvidence:\n{evidence}",
            },
        ],
        format=verdict_schema,
        options={"temperature": 0},
    )

    raw_verdict = response["message"]["content"].strip()
    print(f"Evidence grader raw verdict: {raw_verdict!r}")

    try:
        decision = json.loads(raw_verdict)
    except json.JSONDecodeError:
        return False

    if decision.get("verdict") != "SUPPORTED":
        return False

    quote = " ".join(str(decision.get("quote", "")).lower().split())
    evidence_text = " ".join(evidence.lower().split())

    if not quote or quote not in evidence_text:
        print("No matching evidence quote; treating as insufficient.")
        return False

    return True




# def evidence_is_sufficient(question: str, results: list[dict[str, str | int | float]]) -> bool:
#     """Ask the local ollama model whether retrieved passage supports the question"""
#     if not results:
#         return False
#     evidence = "\n\n".join(
#         f"source: {result['source']}\n"
#         f"title: {result.get('title', '')}\n"
#         f"chunk: {result['text']}"
#         for result in results
#     )

#     response = ollama.chat(
#         model=GENERATION_MODEL,
#         messages=[
#             {
#                 "role": "system",
#                 "content": (
#                     "Judge whether the evidence directly supports answering "
#                     "the question. Reply with exactly SUPPORTED or INSUFFICIENT. "
#                     "Do not answer the question."
#                 ),
#             },
#             {
#                 "role": "user",
#                 "content": f"Question: {question}\nEvidence:\n{evidence}",
#             },
#         ],
#         options={"temperature": 0.0},
#     )
#     verdict = response["message"]["content"].strip().upper()
#     return verdict == "SUPPORTED"

def rewrite_query(question: str, results: list[dict[str, str | int | float]]) -> str:
    """Rewrite the query using terminology from retrieved passgges"""
    snippets = "\n\n".join(
        f"Title: {result.get('title', '')}\n{result['text'][:300]}"
        for result in results
    )
    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Rewrite the search query to improve retrival. "
                    "Preserve the original intent. Do not answer. "
                    "Return only one concise query."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Original question: {question}\n\n"
                    f"Retrieved passages:\n{snippets}"
                ),
            },
        ],
        options={"temperature": 0.0},
    )
    return response["message"]["content"].strip().splitlines()[0].strip('"')

def generate_answer(question: str, results: list[dict[str, str | int | float]]) -> str:
    """Ask the local Ollama model to answer from the retrieved evidence."""
    prompt = build_prompt(question, results)
    response = ollama.chat(
        model=GENERATION_MODEL,
        messages=[{"role": "user", "content": prompt}],
    )
    return response["message"]["content"]

def retrieve_and_rerank(question: str, records: list[dict[str, str | int]], embedding_model: SentenceTransformer, bm25_index: BM25Okapi, reranker: CrossEncoder) -> list[dict[str, str | int | float]]:
    """Retrieve and rerank candidate chunks for a question."""
    dense_candidates = retrieve(
        question, records, embedding_model, top_k=10
    )
    bm25_candidates = retrieve_bm25(
        question, records, bm25_index, top_k=10
    )
    title_candidates = retrieve_by_title(
        question, records, embedding_model, top_k=10
    )

    hybrid_candidates = fuse_with_rrf(
        dense_candidates, bm25_candidates, top_k=10,title_results=title_candidates,
    )

    results = rerank(
        question, hybrid_candidates, reranker, top_k=3
    )

    return results

def main() -> None:
    """Run one question supplied on the command line."""
    if len(sys.argv) < 2:
        print('Usage: python rag_lab.py "Your question here"')
        raise SystemExit(1)

    question = " ".join(sys.argv[1:])
    records = load_documents(DATA_DIR)

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    bm25_index = build_bm25_index(records)
    reranker = CrossEncoder(RERANKING_MODEL)

    results = retrieve_and_rerank(question, records, embedding_model, bm25_index, reranker)

    supported = evidence_is_sufficient(question, results)
    if not supported:
        print("\nEvidence is insufficient. Rewriting query and retrieving again...")
        rewritten_question = rewrite_query(question, results)
        print(f"Rewritten query: {rewritten_question}")
        if rewritten_question and rewritten_question.lower() != question.lower():
            results = retrieve_and_rerank(rewritten_question, records, embedding_model, bm25_index, reranker)
            supported = evidence_is_sufficient(rewritten_question, results)
        if not supported:
            print("\nEvidence is still insufficient after query rewrite. No answer generated.")
            return


    print("\nHybrid-retrieved evidence:")
    for citation_number, result in enumerate(results, start=1):
        title_score = result.get('title_score')
        title_display = f"{title_score:.3f}" if title_score is not None else "n/a"
        print(
            f"[{citation_number}] {result['source']} "
            f"(chunk {result['chunk_number']}; "
            f"dense={result.get('dense_score', 0.0):.3f}, "
            f"BM25={result.get('bm25_score', 0.0):.3f}, "
            f"RRF={result['rrf_score']:.4f})"
            f"Title={title_display}"
        )
        print(f"    {result['text'][:240]}...\n")


    print("Answering with the local Ollama model...")
    answer = generate_answer(question, results)
    print("\nAnswer:\n" + answer)


if __name__ == "__main__":
    main()
