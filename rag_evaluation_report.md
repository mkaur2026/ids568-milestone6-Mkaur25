# RAG Evaluation Report

## 1. Overview

This project implements a Retrieval-Augmented Generation (RAG) pipeline using:
- Sentence Transformers (all-MiniLM-L6-v2) for embeddings
- FAISS for vector similarity search
- Ollama Mistral (7B) for grounded answer generation

The pipeline retrieves relevant document chunks and generates answers strictly grounded in retrieved context.

---

## 2. Dataset and Queries

The evaluation uses:
- 3 documents (rag_intro, chunking_notes, vector_store_notes)
- 10 handcrafted queries covering:
  - RAG concepts
  - Chunking behavior
  - Vector stores and FAISS

Each query is associated with expected relevant source documents.

---

## 3. Retrieval Performance

Evaluation metrics:
- Precision@3
- Recall@3

### Results:
- Average Precision@3: **0.83**
- Average Recall@3: **2.50**

### Observations:
- Most queries correctly retrieved relevant sources (Queries 1–6, 10)
- Some failures occurred when semantic similarity was weak

Example failure:
- Query: *"What is FAISS used for?"*
- Retrieved irrelevant sources
- Precision@3 = 0.00

This indicates embedding limitations or insufficient document diversity.

---

## 4. Grounded Generation Analysis

The model successfully:
- Used retrieved context for answers
- Avoided hallucination when context was missing
- Explicitly stated when information was insufficient (Query 7)

Strengths:
- Strong grounding for most queries
- Clear use of source-based answers

Limitations:
- Sometimes overly cautious (Query 1)
- Does not infer answers beyond provided text

---

## 5. Failure Analysis

### Retrieval Failures
- Occurred when embedding similarity failed
- Example: FAISS query mismatch

### Generation Failures
- Occurred when context lacked explicit phrasing
- Example: acronym expansion not directly stated

### Key Insight:
- Most failures originate from retrieval, not generation

---

## 6. Latency Analysis

Average Latency:
- Retrieval: ~205 ms
- Generation: ~7137 ms
- End-to-End: ~75 seconds for 10 queries

Observations:
- Generation dominates latency
- Retrieval is efficient
- Embedding cost is incurred once

---

## 7. Limitations

- Small dataset limits retrieval diversity
- Character-based chunking introduces broken text segments
- Embedding model may miss semantic matches
- No reranking or advanced retrieval techniques used

---

## 8. Conclusion

The RAG pipeline demonstrates:
- Effective retrieval + grounding integration
- Strong performance on structured queries
- Clear separation of retrieval vs generation failures

Future improvements:
- Better chunking (sentence-based)
- Larger dataset
- Reranking models
- Multi-query retrieval
