# PageWise — Notes

## Document
- **Book_on_llms.pdf** = Jurafsky & Martin, *Speech and Language Processing*, **Chapter 7: Transformers and Pretraining** (draft, Aug 2026)
- 34 pages, all with a real text layer (no scans), ~95k characters
- Layout: 1–29 main content · 29 Summary · 30–31 Historical Notes · 31–33 Exercises · **33–34 References (bibliography)**

---

## PDF noise (spec for `clean_text()`)

### 1. Running headers — REMOVE 🔴
The first 4 lines of almost every page are a header, not content. Three patterns:

| Pages | Pattern (first lines) | Example |
|---|---|---|
| Even pages | `page_no`, `CHAPTER 7`, `•`, `TITLE` | `4 / CHAPTER 7 / • / TRANSFORMERS AND PRETRAINING` |
| Odd pages | `section_no`, `•`, `SECTION TITLE`, `page_no` | `7.1 / • / ATTENTION / 5` |
| Some odd pages | `SECTION TITLE`, `page_no` (no section number) | `EXERCISES / 31`, `Exercises / 33` |

Page 34 uses mixed case: `34 / Chapter 7 / • / Transformers and Pretraining`.
**Rule idea:** drop leading lines while they are a bare number, `•`, `CHAPTER 7`/`Chapter 7`, or a short line ending the header block. Simpler: if line 2 or 3 is `•`, drop the first 4 lines; handle `EXERCISES/Exercises + number` separately.
No footers found (last lines of pages are real content).

### 2. Page 1 front matter — REMOVE 🔴
```
Speech and Language Processing. / Daniel Jurafsky & James H. Martin. / Copyright © 2026. / All / rights reserved. / Draft of August 19, 2026.
```
Copyright/draft notice. The chapter title + epigraph after it can stay.

### 3. Line breaks inside sentences — FIX 🔴
Every printed line ends with `\n`, so sentences are split mid-way.
**Fix:** replace single `\n` with a space (after the hyphen fix below).
Note: PyMuPDF's plain text loses paragraph breaks, so we can't easily tell paragraphs apart; fine for fixed-size chunking.

### 4. Words broken across lines — FIX 🔴 (136 found)
`build-\ning`, `au-\ntoregressive`, `repre-\nsentation`, `infor-\nmation`, ...
**Fix:** `word-\nword` → `wordword`.
⚠️ **Trap:** some are real hyphens: `instruction-\ntuning` should become `instruction-tuning`, not `instructiontuning`. Rule of thumb: if the part after the line break starts lowercase AND the joined word looks like a real word, join; otherwise keep the hyphen. Accept a few mistakes; they barely affect embeddings.

### 5. Figure labels — REMOVE if possible 🟡
Diagram text comes out as runs of tiny lines in random order:
`attention / attention / Self-Attention / Layer / a1 / a2 / a3 / x1 / x2 ...`
**Rule idea:** drop runs of ≥3 consecutive lines that are each < ~15 characters.
**Keep** figure captions (`Figure 7.4 Information flow in causal self-attention...`).

### 6. Broken math — LEAVE 🟡
`ai =\nX\nj≤i\nαijxj\n(7.6)` — Σ shows as `X`, subscripts flattened, equation numbers inline.
Can't reconstruct; rule #5 will remove some fragments.
➡️ **Eval:** don't write questions whose answer is an equation.

### 7. Spacing inside symbols — LEAVE 🟡
`x j`, `αi j`, `−∞to\n∞`. Rare, harmless for embeddings.

### 8. Typographic characters — NORMALIZE 🟡
- 121 curly quotes (`’ ‘ “ ”`) → straight `' "`. Important: eval quote matching fails silently on `we’ll` vs `we'll`.
- 1 ligature (`ﬁ`/`ﬂ`) → `fi`/`fl`.

### 9. References section (pp. 33–34) — KEEP ✅ (decided)
Bibliography entries (`Ba, J. L., J. R. Kiros, and G. E. Hinton. 2016. Layer normal-ization...`).
Decision: **keep** them. Lets the bot answer "which paper introduced layer normalization?"-style questions. Watch in eval whether reference chunks show up wrongly in top-k for normal questions.

### 10. Margin glossary terms — LEAVE 🟡 (found while testing clean_text)
The book prints key terms in the margin; the PDF inserts them mid-sentence:
`resid-\nresidual` → "resid**residual**", `acti-\ngated`, `proba-\nperplexity`, `to-\ndecoding`. ~6 cases.
Can't fix without layout info. Low impact.

### Hyphenation result
136 line-break hyphens → 132 handled correctly. 4 wrong (real compounds joined): `instructiontuning`, `domainspecific`, `readwrite`, `Mixtureof`. Accepted; avoid these exact words in gold quotes.

### Not noise — KEEP
- Headings (`Simplified version of attention`) — help retrieval
- Greek letters / math symbols (`α`, `≤`, `∀`)
- Figure captions
- Genuine hyphenated words (`self-attention`)

---

## Order of operations in `clean_text()`
1. Remove page-1 front matter + running header (per page)
2. Normalize quotes/ligatures
3. Join hyphenated line breaks (`-\n`)
4. Drop runs of tiny lines (figure labels)
5. Replace remaining `\n` with spaces
6. Collapse repeated spaces

---

## First retrieval check (task 40) — `fixed_500`, in-memory cosine search
Script: `backend/scratch/05_search.py` · 187 chunks · top 3 per question

| # | Question | Top 3 (score, page) | Makes sense? |
|---|---|---|---|
| 1 | Why do transformers need positional embeddings? | 0.652 p.17 · 0.631 p.1–2 · 0.622 p.29 | 🟡 **Partly.** All on topic, but none is *the* passage that introduces positional embeddings (p.15–16, ranks 8–16). #1 is about long positions being poorly trained. The question says "why" but the chunks mostly say "what". |
| 2 | What is the residual stream? | 0.626 p.8 · 0.526 p.12 · 0.387 p.11 | ✅ **Yes.** #1 is the definition. Clear gap between #1 and #3. |
| 3 | How does temperature sampling work? | 0.542 p.23 · 0.482 p.23–24 · 0.453 p.22 | ✅ **Yes.** All from the sampling section. #2 is mostly figure numbers (logits/softmax table). |
| 4 | Which paper introduced layer normalization? | 0.617 p.34 · 0.547 p.10 · 0.524 p.11 | ❌ **No.** #1 is the **wrong paper** (Zhang & Sennrich 2019, *RMS* layer norm). The right entry (Ba, Kiros & Hinton 2016) is only **rank 16**, because its chunk is half exercise text from p.32. #2–3 explain layer norm but don't name the paper. |
| 5 | What is the capital of France? (off-topic control) | 0.208 · 0.110 · 0.100 | ✅ **As expected.** Scores far below the real questions (≈0.5–0.65). |

### Takeaways
- **Scores:** on-topic top hits ≈ **0.54–0.65**, off-topic ≈ **0.2**. A cutoff around **0.3–0.4** could later detect "the document doesn't cover this" → answer "I don't know".
- **Word cuts hurt a bit:** chunks start mid-word (`itial positions`, `st converted`, `yer normalizations`). Overlap / recursive chunking should help (D10).
- **Mixed chunks hurt:** a 500-char window that spans two unrelated sections (exercises + references) dilutes the vector → Q4 failed.
- **Bibliography:** reference entries look alike (author, year, title), so a similar-looking wrong entry can win. This is the risk flagged in noise item #9 above. Watch it in the eval.
- **Figure noise** (`1.2 0.9 0.1 -0.5 logits .44 .33`) still ends up in chunks and can rank high.
- ➡️ **Eval ideas:** Q4 (layer norm paper) and Q1 (why positional embeddings) are good hard questions for the gold set.
