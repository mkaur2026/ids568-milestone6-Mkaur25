# RAG Pipeline Diagram

## Overview

This diagram shows the full data flow of the Retrieval-Augmented Generation (RAG) pipeline.

---

## Pipeline Flow

[Raw Documents (.txt files)]
        ↓
[Document Loader]
        ↓
[Chunking Module]
(chunk_size=220, overlap=50)
        ↓
[Embedding Model]
(all-MiniLM-L6-v2)
        ↓
[Vector Store]
(FAISS Index)
        ↓
[User Query]
        ↓
[Query Embedding]
        ↓
[Retriever]
(top-k similarity search)
        ↓
[Retrieved Chunks]
        ↓
[Prompt Construction]
(context + query)
        ↓
[LLM Generator]
(Mistral 7B via Ollama)
        ↓
[Grounded Answer]

---

## Key Components

- Chunker  
  Splits documents into overlapping chunks  
  Controls context granularity  

- Embedder  
  Converts text into vector representations  
  Uses SentenceTransformer model  

- Vector Store (FAISS)  
  Stores embeddings  
  Performs fast similarity search  

- Retriever  
  Finds top-k relevant chunks  

- Generator (LLM)  
  Produces final answer  
  Constrained to provided context  

---

## Decision Points

- Chunk size and overlap selection  
- Top-k retrieval value  
- Prompt design (strict grounding rules)  
- Model selection (7B Mistral)  

---

## Data Transformations

- Text → Chunks  
- Chunks → Embeddings  
- Query → Embedding  
- Embedding → Retrieved Results  
- Retrieved Context → Prompt  
- Prompt → Final Answer  
