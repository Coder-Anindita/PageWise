# PageWise

Document Q&A with Retrieval-Augmented Generation: upload a document, ask questions, and get answers grounded in, and cited to, the source passages.

**What sets it apart:** an evaluation harness that measures retrieval quality across chunking strategies and reranking, with real numbers.

## Project docs
- [Task tracker](docs/TASKS.md)
- [Design decisions](docs/DECISIONS.md)
- [Experiment results](docs/RESULTS.md)

## Stack
Python · LangChain / LangGraph · OpenAI (`text-embedding-3-small`, `gpt-6.2-sol`) · local bge reranker · Qdrant · MongoDB · FastAPI · React (Vite)

## Planned structure
```
/backend
  /core    ingestion, chunking, embedding, retrieval, generation
  /eval    dataset + harness + results
  /api     FastAPI app
/frontend  React UI
/data      source documents
/docs      tasks, decisions, results
```

## Status
🚧 Phase 0: decisions & setup
