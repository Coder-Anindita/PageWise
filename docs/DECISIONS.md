# PageWise — Decisions

| # | Area | Choice | Why |
|---|------|--------|-----|
| D1 | Build order | Core + eval first, app last | Eval is the differentiator; avoids rewrites |
| D2 | Test doc | Jurafsky & Martin, *Speech and Language Processing*, Ch. 7 "Transformers and Pretraining" (34 pages) | Real text layer, a domain I understand (LLMs), varied content: prose, figures, math, references |
| D3 | Language | Python + LangChain + LangGraph | Best RAG/eval ecosystem |
| D4 | Vector store | Qdrant (Docker) | Metadata filters, persistence, production-ready. Rejected FAISS (no real filtering), Chroma, pgvector |
| D5 | Embeddings | OpenAI `text-embedding-3-small` (1536-d) | Cheap, solid baseline. Never change mid-experiment |
| D6 | Chat LLM | OpenAI `gpt-6.2-sol` | Same key as embeddings, structured output |
| D7 | Reranker | Local `BAAI/bge-reranker-base` | Free; OpenAI has no rerank API |
| D8 | Ground truth | `gold_quote` + `page`, not chunk IDs | Chunk IDs change per strategy |
| D9 | Hit definition | Top-k chunk contains gold quote | Metrics: hit@1/3/5, MRR |
| D10 | Experiments | Fixed 256/512/1000, overlap 0/10/15–20%, recursive, semantic, ± reranker | Everything else held constant |
| D11 | Backend / app data / UI | FastAPI · MongoDB · React (Vite) | |
| D13 | Chunk size unit | Characters (not tokens) | Simple, no tokenizer, easy to test; LangChain splitters' default. ≈4 chars per token |
| D14 | Chunk sizes | Baseline `fixed_500`, overlap 0 · Starting app default `fixed_1000`, overlap 150 (15%) · **Final default = eval winner** | Size depends on how much text answers a question, not PDF length. ~1 paragraph fits textbook prose; 10–20% overlap keeps boundary sentences whole |
| D12 | Secrets | `OPENAI_API_KEY`, `QDRANT_URL`, `MONGODB_URI` in `backend/.env` | `.env.example` committed |
