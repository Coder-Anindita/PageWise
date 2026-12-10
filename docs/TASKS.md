# PageWise — Task List

**How to use this:**
- Do the tasks in order and do just one at a time. Each one takes 10–30 minutes.
- Each task has a **✓** that says how you know it's done. Tick the box only when you've checked that yourself.
- Commit at every 💾.
- If you get stuck, tell me the task number.

**How the project grows:** the smallest working piece comes first, then one part is added at a time, and each part is tested before the next one starts.
**LLM call → LLM with context you give it → load PDF → chunks → embeddings → in-memory RAG → Qdrant → LangGraph → eval → experiments → API → UI**

Stack: Python · LangChain/LangGraph · OpenAI (`text-embedding-3-small`, `gpt-6.2-sol`) · Qdrant · local bge reranker · MongoDB · FastAPI · React

---

## M0 — Setup ✅
- [x] **1** Create folders: `backend/core`, `backend/eval`, `backend/api`, `backend/scratch`, `frontend`, `data` — ✓ they exist
- [x] **2** `git init` + `.gitignore` (`.env`, `.venv/`, `__pycache__/`, `node_modules/`, `qdrant_storage/`) — ✓ `git status` shows no junk
- [x] **3** 💾 First commit with the docs
- [x] **4** Create a venv in `backend/` and activate it — ✓ `where python` points inside `.venv`
- [x] **5** `pip install langchain langchain-openai langchain-qdrant qdrant-client pymupdf python-dotenv` — ✓ no errors
- [x] **6** `pip freeze > requirements.txt`
- [x] **7** Create an OpenAI API key and add a few dollars of credit at platform.openai.com — ✓ key copied
- [x] **8** `backend/.env` with `OPENAI_API_KEY=...`, plus `.env.example` with empty values — ✓ `.env` not shown in `git status`

---

## Stage 1 — Talk to the LLM (no documents yet)
*Goal: a working connection to the model, and controlling what it returns.*
- [x] **9** `scratch/01_chat.py`: load `.env`, create `ChatOpenAI(model="gpt-6.2-sol")`, and `invoke("Say hi")` — ✓ prints a reply
- [x] **10** Send a `SystemMessage` ("Answer in exactly one sentence") plus a `HumanMessage` — ✓ the reply follows the rule
- [x] **11** Rewrite it as `ChatPromptTemplate` with a `{question}` variable, then `prompt | llm` — ✓ same behaviour through the chain
- [x] **12** Structured output: Pydantic `Reply(answer: str, confidence: int)` + `.with_structured_output(Reply)` — ✓ prints a Python object, not plain text
- [ ] **13** Print `usage_metadata` for one call — ✓ you know how many tokens a call uses
- [ ] **14** 💾 "basic llm calls"

## Stage 2 — Manual RAG: give the LLM the context yourself
*Goal: build the generation half of RAG first. The rest of the project automates which passages go into the prompt.*
- [ ] **15** Choose your PDF, put it in `data/`, and fill in D2 in `DECISIONS.md`
- [ ] **16** `scratch/02_manual_rag.py`: copy 3 paragraphs from the PDF into a Python list, each with its page number
- [ ] **17** `format_context(passages)` → `[1] (p.12) ...text...` — ✓ print it and it looks right
- [ ] **18** System prompt in `core/prompts.py`: use only the sources, cite them as [n], and say "Not found in the document" when the answer isn't there
- [ ] **19** Pydantic `Citation(source_id: int, quote: str)` and `Answer(answer: str, citations: list[Citation])` in `core/models.py`
- [ ] **20** Ask 3 questions the passages answer — ✓ correct answers that cite the right [n]
- [ ] **21** Ask 2 questions they don't answer — ✓ "Not found in the document" (adjust the prompt until it does)
- [ ] **22** Move `format_context` + `generate(question, passages)` into `core/generate.py` — ✓ the scratch script still works when it imports from `core`
- [ ] **23** 💾 "grounded generation with manual context"

## Stage 3 — Load the PDF
*Goal: clean text, with page numbers, for the whole document.*
- [ ] **24** `core/loader.py`: `load_pdf(path)` → list of `{page, text}` — ✓ prints the page count
- [ ] **25** Print page 5's raw text
- [ ] **26** Write down the noise you see (headers, footers, page numbers, broken words) in `docs/notes.md`
- [ ] **27** `clean_text()`: rejoin hyphenated words (`infor-\nmation` → `information`)
- [ ] **28** `clean_text()`: remove repeated header/footer lines
- [ ] **29** `clean_text()`: collapse extra whitespace
- [ ] **30** Print page 5 before and after cleaning — ✓ the cleaned text looks clean
- [ ] **31** `pip install pytest`; `tests/test_loader.py` tests `clean_text` on a small made-up string — ✓ `pytest` passes
- [ ] **32** 💾 "pdf loading + cleaning"

## Stage 4 — Chunking
*Goal: split the text into chunks that each know their page and character position.*
- [ ] **33** Add a Pydantic `Chunk` to `core/models.py`: `chunk_id, doc_id, text, page, start_char, end_char, strategy`. Decide that size is measured in characters and add this as a row in `DECISIONS.md`
- [ ] **34** In `core/chunking.py`, join the pages into `full_text` and keep `page_starts` (the char offset where each page begins)
- [ ] **35** `page_for_offset(offset)`, plus a test — ✓ offset 0 → page 1, and an offset on page 3 → 3
- [ ] **36** `chunk_fixed(full_text, size)`, no overlap, filling in the page from `start_char`
- [ ] **37** Test: joining all chunk texts gives `full_text` again — ✓ `pytest` passes
- [ ] **38** Add an `overlap` parameter, plus a test that each chunk starts `overlap` characters before the previous one ends — ✓ passes
- [ ] **39** Save `fixed_500` chunks to `data/chunks/fixed_500.json` and read 10 of them yourself
- [ ] **40** 💾 "fixed chunker"

## Stage 5 — Embeddings (understand semantic search)
*Goal: see for yourself how meaning becomes numbers.*
- [ ] **41** `scratch/05_embed.py`: embed "hello" — ✓ prints `1536`
- [ ] **42** Write `cosine_similarity(a, b)` with numpy
- [ ] **43** Embed 4 sentences: 2 that mean the same thing in different words, and 2 unrelated ones. Print the similarity matrix — ✓ the same-meaning pair scores highest
- [ ] **44** `core/embed.py`: `embed_texts(texts)` in batches of 100 — ✓ N texts give N vectors
- [ ] **45** Embed all `fixed_500` chunks and save the vectors to `data/chunks/fixed_500.npy`, so you don't pay to embed them again
- [ ] **46** 💾 "embeddings"

## Stage 6 — First end-to-end RAG (in memory, no database) 🎉
*Goal: a full working RAG in the terminal, with no infrastructure.*
- [ ] **47** `core/retrieve_memory.py`: `search(query, chunks, vectors, k)` → top-k by cosine similarity
- [ ] **48** Try 5 questions, print the top 3 with page and score, and note in `notes.md` whether they make sense
- [ ] **49** `scratch/06_rag.py`: question → `search` → `generate` — ✓ answers questions about your PDF, with citations
- [ ] **50** Ask an unanswerable question end to end — ✓ the model refuses
- [ ] **51** 💾 "first working RAG (in-memory)"

## Stage 7 — Move to Qdrant
*Goal: swap the in-memory search for a real vector database, and prove the results haven't changed.*
- [ ] **52** Install Docker Desktop — ✓ `docker --version` works
- [ ] **53** Run Qdrant: `docker run -d -p 6333:6333 -v ./qdrant_storage:/qdrant/storage qdrant/qdrant` — ✓ `localhost:6333/dashboard` opens
- [ ] **54** `scratch/07_qdrant.py`: connect and list collections — ✓ prints an empty list
- [ ] **55** `core/store.py`: `get_client()` and `ensure_collection()` (1536 dims, cosine), with payload indexes on `strategy` and `doc_id` — ✓ visible in the dashboard
- [ ] **56** `upsert_chunks(chunks, vectors)`: point ID = `uuid5(chunk_id)`, payload = all chunk fields
- [ ] **57** `scripts/ingest.py --strategy fixed_500`: load → clean → chunk → embed → upsert — ✓ dashboard count = number of chunks
- [ ] **58** Run the ingest again — ✓ the count doesn't change
- [ ] **59** `core/retrieve.py`: `retrieve(query, k, strategy)` from Qdrant
- [ ] **60** Run the same 5 questions as task 48 — ✓ Qdrant's top 3 = in-memory top 3
- [ ] **61** Switch `06_rag.py` to use Qdrant's `retrieve` — ✓ same answers
- [ ] **62** 💾 "qdrant"

## Stage 8 — LangGraph
*Goal: make the pipeline a graph, so steps like reranking can be added later as nodes.*
- [ ] **63** `core/graph.py`: state `TypedDict` with `question, config, chunks, answer`
- [ ] **64** `retrieve` node and `generate` node
- [ ] **65** Wire START → retrieve → generate → END, then compile
- [ ] **66** `ask(question, config)` calls the graph — ✓ same answers as task 61
- [ ] **67** 💾 "langgraph pipeline"

## Stage 9 — Eval dataset ⭐ the most important part
*Goal: questions with known correct answers to measure retrieval against.*
- [ ] **68** `eval/dataset.json`: 1 example entry `{id, question, gold_answer, gold_quote, page, type}`. Keep `gold_quote` to **one short sentence** copied word for word
- [ ] **69** 5 direct-fact questions (`"fact"`)
- [ ] **70** 5 paraphrased questions that use different words than the doc (`"paraphrase"`)
- [ ] **71** 5 number or table questions (`"numeric"`)
- [ ] **72** 5 questions that need info from 2 places (`"multi"`)
- [ ] **73** 4 questions the doc can't answer (`"unanswerable"`, `gold_quote: null`)
- [ ] **74** `eval/check_dataset.py`: every `gold_quote` exists in the cleaned text — ✓ all pass
- [ ] **75** 💾 "eval dataset v1"
- [ ] **76** *(later)* Grow to 40–50: the LLM drafts questions, and you check every one against the PDF

## Stage 10 — Eval harness
*Goal: one command that scores a retrieval setup.*
- [ ] **77** `eval/metrics.py`: `normalize(text)` and `is_hit(chunk_text, gold_quote)`
- [ ] **78** `first_hit_rank(retrieved, gold_quote)` → 1-based rank or `None`
- [ ] **79** `hit_at_k(ranks, k)` and `mrr(ranks)`
- [ ] **80** `tests/test_metrics.py`: check the metrics on tiny hand-made data you can work out on paper (e.g. ranks `[1, 3, None]` → MRR 0.444) — ✓ passes
- [ ] **81** `eval/run_eval.py --strategy fixed_500 --k 5`: run every answerable question and print hit@1/3/5 + MRR
- [ ] **82** Save to `eval/results/<config>.json` (metrics + each question's rank)
- [ ] **83** Write the baseline numbers in `RESULTS.md`
- [ ] **84** For every miss, look at the top 3 retrieved and write why it missed in `RESULTS.md`
- [ ] **85** 💾 "eval harness + baseline"

## Stage 11 — Experiments
*Goal: find the best setup. Each experiment = ingest → run eval → add a row to `RESULTS.md`.*
- [ ] **86** fixed 500, overlap 50
- [ ] **87** fixed 500, overlap 100
- [ ] **88** fixed 256, overlap 10%
- [ ] **89** fixed 1024, overlap 10%
- [ ] **90** `RecursiveCharacterTextSplitter` 500/50 (keep char offsets with `add_start_index=True`)
- [ ] **91** 💾 "fixed + recursive experiments"
- [ ] **92** Semantic chunking: split the text into sentences, keeping their offsets
- [ ] **93** Embed the sentences and compute the similarity between each pair of neighbours
- [ ] **94** Start a new chunk where similarity falls below the 25th percentile, with a max-size cap; add a test
- [ ] **95** Ingest `semantic` and run the eval
- [ ] **96** 💾 "semantic chunking"
- [ ] **97** `pip install sentence-transformers`; load `BAAI/bge-reranker-base` — ✓ scores one (question, text) pair
- [ ] **98** `rerank(question, chunks, top_n=5)`
- [ ] **99** Add a `rerank` node to the graph (skipped when `use_reranker=False`) — ✓ `ask()` still works both ways
- [ ] **100** Harness `--rerank` option: retrieve 20 → rerank → top 5
- [ ] **101** Run the 2 best configs with the reranker and add the rows
- [ ] **102** Pick the winner, make it the default config, and write a conclusion in `RESULTS.md`
- [ ] **103** 💾 "reranker + winner"
- [ ] **104** *(Optional)* LLM-as-judge for answer correctness

## Stage 12 — FastAPI backend
*Goal: put the pipeline behind an API, one endpoint at a time.*
- [ ] **105** `pip install fastapi uvicorn python-multipart pymongo`
- [ ] **106** `api/main.py` with `GET /health` — ✓ `uvicorn api.main:app --reload` and `/health` returns ok
- [ ] **107** `POST /ask {question}` using your already-ingested PDF (no upload yet) — ✓ works in the Swagger UI at `/docs`
- [ ] **108** Add CORS for `http://localhost:5173`
- [ ] **109** Run Mongo in Docker and connect — ✓ a test insert shows up
- [ ] **110** `POST /documents`: save the PDF to `data/uploads/` and insert `{doc_id, filename, status: "processing"}` — ✓ the file is saved and the record exists
- [ ] **111** Background task: ingest with the default config, then set status to `ready` or `failed` — ✓ status changes to `ready`
- [ ] **112** `GET /documents` and `GET /documents/{id}`
- [ ] **113** Add a `doc_id` filter to `retrieve()`; `/ask` takes `{doc_id, question}` — ✓ answers only from that doc
- [ ] **114** Accept PDFs only, max 20 MB, with clear error messages
- [ ] **115** Full flow in Swagger: upload → ready → ask — ✓ works
- [ ] **116** 💾 "api"

## Stage 13 — React frontend
*Goal: build the UI one visible piece at a time.*
- [ ] **117** `npm create vite@latest` (React) in `frontend/` — ✓ the dev server runs
- [ ] **118** `src/api.js`, then call `/health` and show "API connected" — ✓ this proves CORS works
- [ ] **119** Question box → `/ask` (hardcoded doc) → show the answer
- [ ] **120** Citation chips `[1] p.12`
- [ ] **121** Click a chip → panel with the quote + page
- [ ] **122** Upload component + poll the status every 2 seconds
- [ ] **123** Document list sidebar; selecting a document sets `doc_id` for `/ask`
- [ ] **124** Loading, error and empty states
- [ ] **125** Basic styling
- [ ] **126** 💾 "frontend"

## Stage 14 — Finish and show it off
- [ ] **127** `docker-compose.yml` for Qdrant + Mongo
- [ ] **128** `eval/run_all.py`: runs every config and prints the full results table
- [ ] **129** Architecture diagram
- [ ] **130** README: results table + what you learned (including what didn't help)
- [ ] **131** Record a demo GIF
- [ ] **132** Write your resume line using your real numbers
- [ ] **133** 💾 "v1 complete"
- [ ] **134** *(Optional)* Deploy
