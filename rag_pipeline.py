import os
import time
import json
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import ollama


def load_documents(folder_path):
    documents = []
    for file_name in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file_name)
        if os.path.isfile(file_path) and file_name.endswith(".txt"):
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
                documents.append({
                    "source": file_name,
                    "content": text
                })
    return documents


def chunk_text(text, chunk_size=220, overlap=50):
    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap

    return chunks


def chunk_documents(documents, chunk_size=220, overlap=50):
    all_chunks = []

    for doc in documents:
        doc_chunks = chunk_text(doc["content"], chunk_size=chunk_size, overlap=overlap)
        for i, chunk in enumerate(doc_chunks):
            all_chunks.append({
                "chunk_id": f"{doc['source']}_chunk_{i}",
                "source": doc["source"],
                "text": chunk
            })

    return all_chunks


def create_embeddings(chunks, model_name="all-MiniLM-L6-v2"):
    start_time = time.time()

    model = SentenceTransformer(model_name, device="cpu")
    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True)

    embedding_time_ms = (time.time() - start_time) * 1000
    return embeddings, model, embedding_time_ms


def create_faiss_index(embeddings):
    start_time = time.time()

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings, dtype=np.float32))

    index_time_ms = (time.time() - start_time) * 1000
    return index, index_time_ms


def retrieve(query, model, index, chunks, k=3):
    start_time = time.time()

    query_embedding = model.encode([query], convert_to_numpy=True)
    distances, indices = index.search(np.array(query_embedding, dtype=np.float32), k)

    retrieval_time_ms = (time.time() - start_time) * 1000

    results = []
    for rank, idx in enumerate(indices[0], start=1):
        results.append({
            "rank": rank,
            "chunk_id": chunks[idx]["chunk_id"],
            "source": chunks[idx]["source"],
            "text": chunks[idx]["text"],
            "distance": float(distances[0][rank - 1])
        })

    return results, retrieval_time_ms


def generate_grounded_answer(query, retrieved_results, model_name="mistral"):
    start_time = time.time()

    context_blocks = []
    for result in retrieved_results:
        block = f"[Source: {result['source']} | Chunk: {result['chunk_id']}]\n{result['text']}"
        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    prompt = f"""
You are a grounded RAG assistant.

Answer the question using ONLY the provided context.
If the context does not contain enough information, say: "The provided context does not contain enough information."
Do not make up facts.
When possible, mention the source file names used.

Context:
{context}

Question:
{query}

Answer:
""".strip()

    response = ollama.chat(
        model=model_name,
        messages=[{"role": "user", "content": prompt}]
    )

    generation_time_ms = (time.time() - start_time) * 1000
    answer = response["message"]["content"]

    return answer, generation_time_ms


def precision_at_k(retrieved_sources, relevant_sources, k):
    top_k = retrieved_sources[:k]
    relevant_found = sum(1 for source in top_k if source in relevant_sources)
    return relevant_found / k if k > 0 else 0.0


def recall_at_k(retrieved_sources, relevant_sources, k):
    top_k = retrieved_sources[:k]
    relevant_found = sum(1 for source in top_k if source in relevant_sources)
    return relevant_found / len(relevant_sources) if len(relevant_sources) > 0 else 0.0


def evaluate_queries(query_file, embedding_model, index, chunks, k=3):
    with open(query_file, "r", encoding="utf-8") as f:
        evaluation_queries = json.load(f)

    evaluation_results = []

    for item in evaluation_queries:
        query = item["query"]
        relevant_sources = item["relevant_sources"]

        retrieved_results, retrieval_time_ms = retrieve(query, embedding_model, index, chunks, k=k)
        grounded_answer, generation_time_ms = generate_grounded_answer(query, retrieved_results)

        retrieved_sources = [result["source"] for result in retrieved_results]
        p_at_k = precision_at_k(retrieved_sources, relevant_sources, k)
        r_at_k = recall_at_k(retrieved_sources, relevant_sources, k)

        evaluation_results.append({
            "query": query,
            "relevant_sources": relevant_sources,
            "retrieved_sources": retrieved_sources,
            "precision_at_k": p_at_k,
            "recall_at_k": r_at_k,
            "retrieval_time_ms": retrieval_time_ms,
            "generation_time_ms": generation_time_ms,
            "grounded_answer": grounded_answer
        })

    return evaluation_results


def main():
    folder = "sample_docs"
    query_file = "evaluation_queries.json"

    overall_start = time.time()

    documents = load_documents(folder)
    print(f"Loaded docs: {len(documents)}")

    chunks = chunk_documents(documents, chunk_size=220, overlap=50)
    print(f"Total chunks: {len(chunks)}")

    embeddings, embedding_model, embedding_time_ms = create_embeddings(chunks)
    index, index_time_ms = create_faiss_index(embeddings)

    evaluation_results = evaluate_queries(query_file, embedding_model, index, chunks, k=3)

    total_time_ms = (time.time() - overall_start) * 1000

    avg_precision = sum(item["precision_at_k"] for item in evaluation_results) / len(evaluation_results)
    avg_recall = sum(item["recall_at_k"] for item in evaluation_results) / len(evaluation_results)
    avg_retrieval_time = sum(item["retrieval_time_ms"] for item in evaluation_results) / len(evaluation_results)
    avg_generation_time = sum(item["generation_time_ms"] for item in evaluation_results) / len(evaluation_results)

    print("\nEvaluation Results:")
    for i, result in enumerate(evaluation_results, start=1):
        print(f"\nQuery {i}: {result['query']}")
        print(f"Relevant Sources: {result['relevant_sources']}")
        print(f"Retrieved Sources: {result['retrieved_sources']}")
        print(f"Precision@3: {result['precision_at_k']:.2f}")
        print(f"Recall@3: {result['recall_at_k']:.2f}")
        print(f"Grounded Answer: {result['grounded_answer']}")

    print("\nOverall Metrics:")
    print(f"Average Precision@3: {avg_precision:.2f}")
    print(f"Average Recall@3: {avg_recall:.2f}")
    print(f"Average Retrieval Time: {avg_retrieval_time:.2f} ms")
    print(f"Average Generation Time: {avg_generation_time:.2f} ms")
    print(f"Embedding Time: {embedding_time_ms:.2f} ms")
    print(f"Index Creation Time: {index_time_ms:.2f} ms")
    print(f"End-to-End Time: {total_time_ms:.2f} ms")

    output = {
        "documents_loaded": len(documents),
        "chunks_created": len(chunks),
        "models": {
            "embedding_model": "all-MiniLM-L6-v2",
            "generation_model": "mistral"
        },
        "latency_ms": {
            "embedding": embedding_time_ms,
            "index_creation": index_time_ms,
            "average_retrieval": avg_retrieval_time,
            "average_generation": avg_generation_time,
            "end_to_end": total_time_ms
        },
        "overall_metrics": {
            "average_precision_at_3": avg_precision,
            "average_recall_at_3": avg_recall
        },
        "evaluation_results": evaluation_results
    }

    with open("rag_evaluation_results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\nSaved evaluation output to rag_evaluation_results.json")


if __name__ == "__main__":
    main()
