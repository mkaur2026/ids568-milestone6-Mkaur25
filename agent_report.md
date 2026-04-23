# Agent Report

## 1. Overview

This project implements a lightweight multi-tool agent for document-based question answering and summarization.

The agent includes:
- a **retriever tool** for factual and document-grounded questions
- a **summarizer tool** for summary-style requests
- a simple **routing policy** that selects either one tool or a two-step retrieval-then-summarization workflow
- observable **JSON traces** stored in `agent_traces/`

The final workflow uses a real open-weight local model:
- **Mistral 7B via Ollama**

---

## 2. Tool Selection Policy

The agent uses a simple routing rule based on the user query.

### Retriever Tool
The retriever is selected for:
- factual questions
- definitions
- explanations
- document-based questions

Examples:
- "What is RAG?"
- "Why is chunking important?"
- "What is FAISS used for?"

### Summarizer Tool
The summarizer is selected for:
- summarize
- summary
- brief
- condense

Example:
- "Summarize what a vector store does."

### Retrieval-Then-Summarization Workflow
The agent uses both tools when a query explicitly requires finding information first and then summarizing it.

Example:
- "Retrieve the information about vector stores and then summarize it briefly."

This makes the workflow more clearly multi-step:
1. retrieve relevant document content
2. summarize the retrieved evidence

This routing logic is intentionally simple and observable so that tool decisions are easy to inspect and explain.

---

## 3. Retrieval Integration

The retriever tool loads the same document corpus used in Part 1:
- `rag_intro.txt`
- `chunking_notes.txt`
- `vector_store_notes.txt`

For each query, it:
1. compares the query against available documents
2. returns the top matching results
3. passes retrieved context into the LLM
4. generates a grounded answer using Mistral

For the retrieval-then-summarization workflow, the agent first retrieves relevant content and then passes that retrieved context into the summarizer tool.

This makes retrieval a callable tool inside the agent workflow.

---

## 4. Evaluation Tasks

The agent was evaluated on 10 tasks:

1. What is RAG?
2. What problem does RAG help reduce?
3. What are the main steps in a RAG pipeline?
4. Why is chunking important?
5. What happens if chunks are too small?
6. What happens if chunks are too large?
7. What is FAISS used for?
8. What does a vector store do?
9. How is similarity measured in a RAG system?
10. Retrieve the information about vector stores and then summarize it briefly.

Each task produced a trace file showing:
- thought
- routing decision
- action
- observation
- final answer

---

## 5. Performance Analysis

### Strengths
- Tool selection is transparent and easy to debug
- Retrieval integration is simple and functional
- The agent successfully handles factual lookup, direct summarization, and a simple two-step retrieval-then-summarization workflow
- Traces provide clear evidence trails for each task

### Weaknesses
- Routing logic is rule-based, not learned
- Retrieval is lightweight and not as strong as the FAISS-based retriever in Part 1
- Small document set limits task diversity
- The multi-step workflow is still simple and does not support more advanced planning

---

## 6. Failure Analysis

Potential failure cases include:
- wrong tool selection for ambiguous queries
- retrieval misses when query wording does not match document wording well
- incomplete answers when relevant information is not retrieved
- overly simple routing for more complex multi-step tasks

The biggest limitation is that the agent is intentionally lightweight for stability and transparency, so it trades sophistication for reliability.

---

## 7. Model Quality and Latency Tradeoffs

The system uses **Mistral 7B via Ollama** because it satisfies the assignment requirement for a real open-weight local model.

### Tradeoffs
- **Quality:** good enough for grounded answers and summarization on a small corpus
- **Latency:** slower than retrieval, because generation dominates runtime
- **Reliability:** local inference avoids external API dependence

Generation latency is the main bottleneck, while retrieval and routing are relatively fast.

---

## 8. Conclusion

The agent demonstrates:
- multi-tool coordination
- retrieval as a callable tool
- observable decision traces
- grounded answering with a real local 7B model
- a simple retrieval-then-summarization workflow

Future improvements:
- use FAISS-based retrieval directly inside the agent
- add a classifier-based router
- support richer multi-step task decomposition
- improve summarization with stronger evidence selection
