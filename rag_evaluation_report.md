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
- Average Precision@3: **0.30**
- Average Recall@3: **0.90**

### Observations:
- The pipeline often retrieved at least one relevant source, but precision was lower because top-3 results sometimes included irrelevant documents.
- Recall remained relatively strong because relevant documents were frequently present in the retrieved set.
- Retrieval performance was strong for RAG and chunking-related queries, but weaker for vector store and FAISS-related queries.
- This indicates limitations in embedding similarity for certain query types.

---

## 4. Grounded Generation Analysis

The model successfully:
- Used retrieved context for answers
- Avoided hallucination when context was missing
- Explicitly stated when information was insufficient (e.g., FAISS-related queries)

Strengths:
- Strong grounding for most queries
- Answers tied to retrieved evidence
- Clear use of source-based reasoning

Limitations:
- Occasionally overly cautious when information is implicit
- Does not infer beyond explicitly provided context

---

## 5. Failure Analysis

### Retrieval Failures
- Occurred when semantic similarity between query and documents was weak
- Example: FAISS-related query retrieved irrelevant chunks

### Generation Failures
- Occurred when context did not explicitly contain the answer
- Example: acronym expansion not directly stated

### Key Insight
- Most failures originate from retrieval rather than generation
- Improving retrieval would significantly improve overall performance

---

## 6. Latency Analysis

Average Latency:
- Retrieval: **131.14 ms**
- Generation: **6057.75 ms**
- Embedding: **1773.17 ms**
- Index creation: **0.28 ms**
- End-to-End runtime (10 queries): **63668.58 ms**

### Observations:
- Generation dominates total latency
- Retrieval is fast and efficient
- Embedding and indexing are one-time costs
- The system is bottlenecked by LLM inference

---

## 7. Limitations

- Small dataset limits retrieval diversity
- Character-based chunking can split words awkwardly
- Embedding model may miss semantic relationships
- No reranking or query expansion techniques used
- Retrieval quality varies significantly across query types

---

## 8. Conclusion

The RAG pipeline demonstrates:
- Effective integration of retrieval and generation
- Strong grounding behavior using a real 7B model
- Clear separation of retrieval vs generation failures

Overall:
- Retrieval is moderately accurate but improvable
- Generation is reliable when context is sufficient
- System performance is primarily limited by retrieval quality

### Future Improvements:
- Use sentence-based or semantic chunking
- Expand document corpus
- Add reranking models
- Use multi-query retrieval strategies
- Improve embedding quality for better semantic matching
