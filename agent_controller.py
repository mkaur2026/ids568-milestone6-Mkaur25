import os
import json
import time
from datetime import datetime
import ollama


def load_documents(folder_path="sample_docs"):
    documents = []
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and file_name.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                documents.append({
                    "source": file_name,
                    "content": f.read().strip()
                })
    return documents


class RetrievalTool:
    def __init__(self, documents):
        self.name = "retriever"
        self.description = "Use for factual questions and document-based answers."
        self.documents = documents

    def run(self, query):
        start_time = time.time()
        query_words = set(query.lower().replace("?", "").replace(".", "").split())

        scored_results = []
        for doc in self.documents:
            doc_words = set(doc["content"].lower().replace(".", "").replace(",", "").split())
            score = len(query_words.intersection(doc_words))
            scored_results.append({
                "source": doc["source"],
                "text": doc["content"],
                "score": score
            })

        scored_results.sort(key=lambda x: x["score"], reverse=True)
        top_results = scored_results[:3]

        latency_ms = (time.time() - start_time) * 1000

        return {
            "tool_name": self.name,
            "query": query,
            "results": top_results,
            "latency_ms": latency_ms
        }


class SummarizerTool:
    def __init__(self, model_name="mistral"):
        self.name = "summarizer"
        self.description = "Use for summarize, brief, or condensed explanation requests."
        self.model_name = model_name

    def run(self, text):
        start_time = time.time()

        prompt = f"""
Summarize the following text in 2-3 clear sentences.
Only use the provided text.

Text:
{text}

Summary:
""".strip()

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}]
        )

        latency_ms = (time.time() - start_time) * 1000

        return {
            "tool_name": self.name,
            "input_text": text,
            "summary": response["message"]["content"],
            "latency_ms": latency_ms
        }


class AgentController:
    def __init__(self, retriever_tool, summarizer_tool):
        self.retriever_tool = retriever_tool
        self.summarizer_tool = summarizer_tool

    def route_query(self, query):
        query_lower = query.lower()

        if "retrieve" in query_lower and any(word in query_lower for word in ["summarize", "summary", "brief", "condense"]):
            return "retrieve_then_summarize", "The query asks to retrieve information first and then summarize it, so both tools should be used."
        elif any(word in query_lower for word in ["summarize", "summary", "brief", "condense"]):
            return "summarizer", "The user asked for a summary, so the summarizer tool should be used."
        else:
            return "retriever", "The user asked for factual information, so the retriever tool should be used."

    def run(self, query):
        trace = {
            "trace_id": datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
            "query": query,
            "steps": [],
            "final_answer": None,
            "success": True
        }

        overall_start = time.time()

        selected_tool, reason = self.route_query(query)

        trace["steps"].append({
            "type": "thought",
            "content": f"Analyzing query: {query}"
        })

        trace["steps"].append({
            "type": "routing_decision",
            "selected_tool": selected_tool,
            "reason": reason
        })

        if selected_tool == "retriever":
            retrieval_output = self.retriever_tool.run(query)

            trace["steps"].append({
                "type": "action",
                "tool": "retriever",
                "input": query
            })

            trace["steps"].append({
                "type": "observation",
                "tool_output": retrieval_output
            })

            context = "\n\n".join(
                [f"[Source: {item['source']}]\n{item['text']}" for item in retrieval_output["results"]]
            )

            prompt = f"""
You are a grounded assistant.
Answer the question using ONLY the retrieved context.
If the context does not contain enough information, say: "The provided context does not contain enough information."

Context:
{context}

Question:
{query}

Answer:
""".strip()

            response = ollama.chat(
                model="mistral",
                messages=[{"role": "user", "content": prompt}]
            )

            final_answer = response["message"]["content"]

        elif selected_tool == "summarizer":
            summary_output = self.summarizer_tool.run(query)

            trace["steps"].append({
                "type": "action",
                "tool": "summarizer",
                "input": query
            })

            trace["steps"].append({
                "type": "observation",
                "tool_output": summary_output
            })

            final_answer = summary_output["summary"]

        elif selected_tool == "retrieve_then_summarize":
            retrieval_output = self.retriever_tool.run(query)

            trace["steps"].append({
                "type": "action",
                "tool": "retriever",
                "input": query
            })

            trace["steps"].append({
                "type": "observation",
                "tool_output": retrieval_output
            })

            context = "\n\n".join(
                [f"[Source: {item['source']}]\n{item['text']}" for item in retrieval_output["results"]]
            )

            summary_output = self.summarizer_tool.run(context)

            trace["steps"].append({
                "type": "action",
                "tool": "summarizer",
                "input": context
            })

            trace["steps"].append({
                "type": "observation",
                "tool_output": summary_output
            })

            final_answer = summary_output["summary"]

        else:
            final_answer = "No valid tool selected."
            trace["success"] = False

        trace["final_answer"] = final_answer
        trace["total_duration_ms"] = (time.time() - overall_start) * 1000

        return trace


def save_trace(trace, output_dir="agent_traces"):
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, f"{trace['trace_id']}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(trace, f, indent=2)
    return file_path


def main():
    documents = load_documents("sample_docs")
    retriever_tool = RetrievalTool(documents)
    summarizer_tool = SummarizerTool(model_name="mistral")
    agent = AgentController(retriever_tool, summarizer_tool)

    test_queries = [
        "What is RAG?",
        "What problem does RAG help reduce?",
        "What are the main steps in a RAG pipeline?",
        "Why is chunking important?",
        "What happens if chunks are too small?",
        "What happens if chunks are too large?",
        "What is FAISS used for?",
        "What does a vector store do?",
        "How is similarity measured in a RAG system?",
        "Retrieve the information about vector stores and then summarize it briefly."
    ]

    for query in test_queries:
        trace = agent.run(query)
        saved_path = save_trace(trace)

        print("\n==============================")
        print(f"Query: {query}")
        print(f"Final Answer: {trace['final_answer']}")
        print(f"Trace saved to: {saved_path}")
        print("==============================\n")


if __name__ == "__main__":
    main()
