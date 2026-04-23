# IDS 568 Milestone 6 - RAG & Agentic Pipeline

## Overview

This repository contains the Milestone 6 submission for IDS 568.

It includes:
- Part 1: Retrieval-Augmented Generation (RAG) pipeline
- Part 2: Multi-tool agent with retrieval integration

The system uses:
- all-MiniLM-L6-v2 for embeddings
- FAISS for vector indexing
- Mistral 7B via Ollama for grounded answer generation and summarization

---

## Repository Structure

- rag_pipeline.py — RAG pipeline and evaluation  
- rag_evaluation_report.md — Part 1 evaluation report  
- rag_pipeline_diagram.md — Part 1 pipeline diagram  
- agent_controller.py — Multi-tool agent  
- agent_report.md — Part 2 report  
- agent_traces/ — JSON traces for 10 evaluation tasks  
- evaluation_queries.json — 10 handcrafted RAG evaluation queries  
- requirements.txt — pinned dependencies  
- sample_docs/ — small document corpus used for testing and evaluation  

---

## Setup Instructions

### 1. Clone the repository
git clone https://github.com/mkaur2026/ids568-milestone6-Mkaur25.git  
cd ids568-milestone6-Mkaur25  

### 2. Create and activate a virtual environment
python3.10 -m venv .venv  
source .venv/bin/activate  

### 3. Install dependencies
pip install -r requirements.txt  

### 4. Install and start Ollama
brew install ollama  
ollama serve  

Open another terminal tab and run:  
ollama pull mistral  

---

## Model and Serving Details

- Embedding model: sentence-transformers/all-MiniLM-L6-v2  
- Generation model: mistral  
- Size class: 7B  
- Serving stack: Ollama  
- Hardware/runtime: local MacBook Air (Apple Silicon)  
- Typical generation latency: ~3.5s to 9s per query  

---

## Usage

### Run Part 1: RAG Pipeline Evaluation
python rag_pipeline.py  

This runs:
- document loading  
- chunking  
- embedding generation  
- FAISS indexing  
- retrieval  
- grounded generation  
- 10-query evaluation  

### Run Part 2: Agent Controller
python agent_controller.py  

This runs the multi-tool agent on 10 evaluation tasks, including a retrieval-then-summarization workflow, and saves traces in agent_traces/.

---

## Architecture Overview

### Part 1: RAG Pipeline  
Documents → Chunking → Embeddings → FAISS → Retrieval → Prompt Construction → Mistral → Grounded Answer  

### Part 2: Agent  
User Query → Routing Logic → Retriever or Summarizer Tool → Mistral → Final Answer + Trace  

---

## Known Limitations

- The document corpus is small  
- Chunking is character-based and may split words awkwardly  
- Agent routing is rule-based rather than model-based  
- Retrieval quality is limited by the small dataset  
- No reranking or advanced query expansion is used  
