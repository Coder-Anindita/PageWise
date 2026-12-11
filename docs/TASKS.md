# PageWise — Task List

**How to use this:**
- Do the tasks in order and do just one at a time. Each one takes 10–30 minutes.
- Each task has a **✓** that says how you know it's done. Tick the box only when you've checked that yourself.
- Commit at every 💾.
- If you get stuck, tell me the task number.

**How the project grows:** the smallest working piece comes first, then one part is added at a time, and each part is tested before the next one starts.
**LLM call → load PDF → chunks → embeddings → retrieval → grounded answers (in-memory RAG) → Qdrant → LangGraph → eval → experiments → API → UI**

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
- [x] **13** Print `usage_metadata` for one call — ✓ you know how many tokens a call uses
- [x] **14** 💾 "basic llm calls"


## Stage 2 — Load the PDF
*Goal: clean text, with page numbers, for the whole document.*
- [x] **15** Choose your PDF, put it in `data/`, and fill in D2 in `DECISIONS.md`
- [x] **16** `core/loader.py`: `load_pdf(path)` → list of `{page, text}` — ✓ prints the page count
- [x] **17** Print page 5's raw text
- [ ] **18** Write down the noise you see (headers, footers, page numbers, broken words) in `docs/notes.md`
- [x] **19** `clean_text()`: rejoin hyphenated words (`infor-\nmation` → `information`)
- [x] **20** `clean_text()`: remove repeated header/footer lines
- [x] **21** `clean_text()`: collapse extra whitespace
- [x] **22** Print page 5 before and after cleaning — ✓ the cleaned text looks clean
- [x] **23** `pip install pytest`; `tests/test_loader.py` tests `clean_text` on a small made-up string — ✓ `pytest` passes
- [x] **24** 💾 "pdf loading + cleaning"

## Stage 3 — Chunking
*Goal: split the text into chunks that each know their page and character position.*
- [x] **25** Add a Pydantic `Chunk` to `core/models.py`: `chunk_id, doc_id, text, page, start_char, end_char, strategy`. Decide that size is measured in characters and add this as a row in `DECISIONS.md`
- [x] **26** In `core/chunking.py`, join the pages into `full_text` and keep `page_starts` (the char offset where each page begins)
- [x] **27** `page_for_offset(offset)`, plus a test — ✓ offset 0 → page 1, and an offset on page 3 → 3
- [x] **28** `chunk_fixed(full_text, size)`, no overlap, filling in the page from `start_char`
- [x] **29** Test: joining all chunk texts gives `full_text` again — ✓ `pytest` passes
- [x] **30** Add an `overlap` parameter, plus a test that each chunk starts `overlap` characters before the previous one ends — ✓ passes
- [x] **31** Save `fixed_500` chunks to `data/chunks/fixed_500.json` and read 10 of them yourself
- [x] **32** 💾 "fixed chunker"

## Stage 4 — Embeddings (understand semantic search)
*Goal: see for yourself how meaning becomes numbers.*
- [x] **33** `scratch/04_embed.py`: embed "hello" — ✓ prints `1536`
- [x] **34** Write `cosine_similarity(a, b)` with numpy
- [x] **35** Embed 4 sentences: 2 that mean the same thing in different words, and 2 unrelated ones. Print the similarity matrix — ✓ the same-meaning pair scores highest
- [x] **36** `core/embed.py`: `embed_texts(texts)` in batches of 100 — ✓ N texts give N vectors
- [x] **37** Embed all `fixed_500` chunks and save the vectors to `data/chunks/fixed_500.npy`, so you don't pay to embed them again
- [ ] **38** 💾 "embeddings"

## Stage 5 — Retrieval (in memory, no database)
*Goal: given a question, automatically find the chunks that answer it.*
- [ ] **39** `core/retrieve_memory.py`: `search(query, chunks, vectors, k)` → top-k `(chunk, score)` by cosine similarity
- [ ] **40** `scratch/05_search.py`: try 5 questions, print the top 3 with page and score, and note in `notes.md` whether they make sense
- [ ] **41** Sanity test: copy a sentence from one chunk and search for it — ✓ that chunk comes back at rank 1
- [ ] **42** 💾 "in-memory retrieval"

## Stage 6 — Grounded answers from retrieved chunks 🎉 (first end-to-end RAG)
*Goal: the retriever picks the context, and the LLM answers only from it, with citations.*
- [ ] **43** `format_context(chunks)` → `[1] (p.12) ...text...` — ✓ print it for the top 5 chunks of one question and it looks right
- [ ] **44** System prompt in `core/prompts.py`: use only the sources, cite them as [n], and say "Not found in the document" when the answer isn't there
- [ ] **45** Pydantic `Citation(source_id: int, quote: str)` and `Answer(answer: str, citations: list[Citation])` in `core/models.py`
- [ ] **46** `core/generate.py`: `generate(question, chunks)` = prompt + `with_structured_output(Answer)`
- [ ] **47** `scratch/06_rag.py`: question → `search` → `generate` → print the answer and its citations with page numbers — ✓ runs end to end
- [ ] **48** Ask 3 questions your PDF answers — ✓ correct answers, and each cited chunk really contains the answer
- [ ] **49** Ask 2 questions it doesn't answer — ✓ "Not found in the document" (adjust the prompt until it does)
- [ ] **50** `validate_citations()`: every `source_id` refers to a retrieved chunk
- [ ] **51** `validate_citations()`: every quote appears in its chunk; print a warning if not
- [ ] **52** 💾 "first working RAG (in-memory)"

## Stage 7 — Move to Qdrant
*Goal: swap the in-memory search for a real vector database, and prove the results haven't changed.*
- [ ] **53** Install Docker Desktop — ✓ `docker --version` works
- [ ] **54** Run Qdrant: `docker run -d -p 6333:6333 -v ./qdrant_storage:/qdrant/storage qdrant/qdrant` — ✓ `localhost:6333/dashboard` opens
- [ ] **55** `scratch/07_qdrant.py`: connect and list collections — ✓ prints an empty list
- [ ] **56** `core/store.py`: `get_client()` and `ensure_collection()` (1536 dims, cosine), with payload indexes on `strategy` and `doc_id` — ✓ visible in the dashboard
- [ ] **57** `upsert_chunks(chunks, vectors)`: point ID = `uuid5(chunk_id)`, payload = all chunk fields
- [ ] **58** `scripts/ingest.py --strategy fixed_500`: load → clean → chunk → embed → upsert — ✓ dashboard count = number of chunks
- [ ] **59** Run the ingest again — ✓ the count doesn't change
- [ ] **60** `core/retrieve.py`: `retrieve(query, k, strategy)` from Qdrant
- [ ] **61** Run the same 5 questions as task 40 — ✓ Qdrant's top 3 = in-memory top 3
- [ ] **62** Switch `06_rag.py` to use Qdrant's `retrieve` — ✓ same answers
- [ ] **63** 💾 "qdrant"

## Stage 8 — LangGraph
*Goal: make the pipeline a graph, so steps like reranking can be added later as nodes.*
- [ ] **64** `core/graph.py`: state `TypedDict` with `question, config, chunks, answer`
- [ ] **65** `retrieve` node and `generate` node
- [ ] **66** Wire START → retrieve → generate → END, then compile
- [ ] **67** `ask(question, config)` calls the graph — ✓ same answers as task 62
- [ ] **68** 💾 "langgraph pipeline"

## Stage 9 — Eval dataset ⭐ the most important part
*Goal: questions with known correct answers to measure retrieval against.*
- [ ] **69** `eval/dataset.json`: 1 example entry `{id, question, gold_answer, gold_quote, page, type}`. Keep `gold_quote` to **one short sentence** copied word for word
- [ ] **70** 5 direct-fact questions (`"fact"`)
- [ ] **71** 5 paraphrased questions that use different words than the doc (`"paraphrase"`)
- [ ] **72** 5 number or table questions (`"numeric"`)
- [ ] **73** 5 questions that need info from 2 places (`"multi"`)
- [ ] **74** 4 questions the doc can't answer (`"unanswerable"`, `gold_quote: null`)
- [ ] **75** `eval/check_dataset.py`: every `gold_quote` exists in the cleaned text — ✓ all pass
- [ ] **76** 💾 "eval dataset v1"
- [ ] **77** *(later)* Grow to 40–50: the LLM drafts questions, and you check every one against the PDF

## Stage 10 — Eval harness
*Goal: one command that scores a retrieval setup.*
- [ ] **78** `eval/metrics.py`: `normalize(text)` and `is_hit(chunk_text, gold_quote)`
- [ ] **79** `first_hit_rank(retrieved, gold_quote)` → 1-based rank or `None`
- [ ] **80** `hit_at_k(ranks, k)` and `mrr(ranks)`
- [ ] **81** `tests/test_metrics.py`: check the metrics on tiny hand-made data you can work out on paper (e.g. ranks `[1, 3, None]` → MRR 0.444) — ✓ passes
- [ ] **82** `eval/run_eval.py --strategy fixed_500 --k 5`: run every answerable question and print hit@1/3/5 + MRR
- [ ] **83** Save to `eval/results/<config>.json` (metrics + each question's rank)
- [ ] **84** Write the baseline numbers in `RESULTS.md`
- [ ] **85** For every miss, look at the top 3 retrieved and write why it missed in `RESULTS.md`
- [ ] **86** 💾 "eval harness + baseline"

## Stage 11 — Experiments
*Goal: find the best setup. Each experiment = ingest → run eval → add a row to `RESULTS.md`.*
- [ ] **87** fixed 500, overlap 50
- [ ] **88** fixed 500, overlap 100
- [ ] **89** fixed 256, overlap 10%
- [ ] **90** fixed 1024, overlap 10%
- [ ] **91** `RecursiveCharacterTextSplitter` 500/50 (keep char offsets with `add_start_index=True`)
- [ ] **92** 💾 "fixed + recursive experiments"
- [ ] **93** Semantic chunking: split the text into sentences, keeping their offsets
- [ ] **94** Embed the sentences and compute the similarity between each pair of neighbours
- [ ] **95** Start a new chunk where similarity falls below the 25th percentile, with a max-size cap; add a test
- [ ] **96** Ingest `semantic` and run the eval
- [ ] **97** 💾 "semantic chunking"
- [ ] **98** `pip install sentence-transformers`; load `BAAI/bge-reranker-base` — ✓ scores one (question, text) pair
- [ ] **99** `rerank(question, chunks, top_n=5)`
- [ ] **100** Add a `rerank` node to the graph (skipped when `use_reranker=False`) — ✓ `ask()` still works both ways
- [ ] **101** Harness `--rerank` option: retrieve 20 → rerank → top 5
- [ ] **102** Run the 2 best configs with the reranker and add the rows
- [ ] **103** Pick the winner, make it the default config, and write a conclusion in `RESULTS.md`
- [ ] **104** 💾 "reranker + winner"
- [ ] **105** *(Optional)* LLM-as-judge for answer correctness

## Stage 12 — FastAPI backend
*Goal: put the pipeline behind an API, one endpoint at a time.*
- [ ] **106** `pip install fastapi uvicorn python-multipart pymongo`
- [ ] **107** `api/main.py` with `GET /health` — ✓ `uvicorn api.main:app --reload` and `/health` returns ok
- [ ] **108** `POST /ask {question}` using your already-ingested PDF (no upload yet) — ✓ works in the Swagger UI at `/docs`
- [ ] **109** Add CORS for `http://localhost:5173`
- [ ] **110** Run Mongo in Docker and connect — ✓ a test insert shows up
- [ ] **111** `POST /documents`: save the PDF to `data/uploads/` and insert `{doc_id, filename, status: "processing"}` — ✓ the file is saved and the record exists
- [ ] **112** Background task: ingest with the default config, then set status to `ready` or `failed` — ✓ status changes to `ready`
- [ ] **113** `GET /documents` and `GET /documents/{id}`
- [ ] **114** Add a `doc_id` filter to `retrieve()`; `/ask` takes `{doc_id, question}` — ✓ answers only from that doc
- [ ] **115** Accept PDFs only, max 20 MB, with clear error messages
- [ ] **116** Full flow in Swagger: upload → ready → ask — ✓ works
- [ ] **117** 💾 "api"

## Stage 13 — React frontend
*Goal: build the UI one visible piece at a time.*
- [ ] **118** `npm create vite@latest` (React) in `frontend/` — ✓ the dev server runs
- [ ] **119** `src/api.js`, then call `/health` and show "API connected" — ✓ this proves CORS works
- [ ] **120** Question box → `/ask` (hardcoded doc) → show the answer
- [ ] **121** Citation chips `[1] p.12`
- [ ] **122** Click a chip → panel with the quote + page
- [ ] **123** Upload component + poll the status every 2 seconds
- [ ] **124** Document list sidebar; selecting a document sets `doc_id` for `/ask`
- [ ] **125** Loading, error and empty states
- [ ] **126** Basic styling
- [ ] **127** 💾 "frontend"

## Stage 14 — Finish and show it off
- [ ] **128** `docker-compose.yml` for Qdrant + Mongo
- [ ] **129** `eval/run_all.py`: runs every config and prints the full results table
- [ ] **130** Architecture diagram
- [ ] **131** README: results table + what you learned (including what didn't help)
- [ ] **132** Record a demo GIF
- [ ] **133** Write your resume line using your real numbers
- [ ] **134** 💾 "v1 complete"
- [ ] **135** *(Optional)* Deploy
