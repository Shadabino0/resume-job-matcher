# Resume–Job Matcher

Ranks scraped job postings (Persian/English, mostly AI/ML roles on JobVision) against **one resume**, then writes a two-tier report:

1. **Strong matches** – top 10
2. **Related, but not a full match** – next 12

Each posting in the report comes with facts read straight from the text (years of experience, military-service/gender notes), a short LLM summary of what the posting asks for, and a transparent check of which of those skills appear in the resume.

> **Scope:** this is a retrieval + ranking system with a small LLM extraction step. It is *not* a full RAG chatbot, and it does not decide whether you should apply.

## Pipeline

```
scraper/ ──> import_jobs.py ──> data/jobs/*.txt
                                     │
                          clean.py (remove site menu/footer and "similar jobs" cards)
                                     │
        ┌────────────────────────────┴───────────────────────────┐
  multilingual-e5-small embeddings                          BM25 (keywords)
        └────────────────────────────┬───────────────────────────┘
                     Reciprocal Rank Fusion (RRF)
                                     │
                      tier 1 (top 10) / tier 2 (next 12)
                                     │
   regex facts + Ollama (qwen2.5:3b) reads the *posting only* + skill lookup in the resume
                                     │
                         reports/matches_<date>.md
```

Design choice: the small LLM only **extracts** from one text (the posting). The comparison with the resume is done by ordinary code, so every "found / not found" claim can be checked. An earlier version asked the LLM to compare resume and posting together; it mixed up the two texts and gave inconsistent answers, so that design was dropped.

## Evaluation

* 1 resume, **68 hand-labeled postings** (0 = unrelated: 44, 1 = related but not a fit: 13, 2 = strong fit: 11), one labeler.
* 18 of the 68 labels were written *after* seeing an early model output, so they may be biased. Results are also reported without them (below).
* Metric: AUC (probability that a strong-fit posting is ranked above a non-strong one; 0.5 = chance), with 95% bootstrap intervals; P@10 and NDCG@10 for the top of the list. Random P@10 ≈ 0.16.

| Task | Embedding | BM25 | **RRF (used)** | Skill overlap |
|---|---|---|---|---|
| A. strong fit (2) vs. rest, AUC | 0.88 [0.80, 0.96] | 0.93 [0.87, 0.98] | **0.91 [0.83, 0.97]** | 0.75 [0.59, 0.89] |
| B. related (1–2) vs. unrelated (0), AUC | 0.92 [0.81, 0.99] | 0.86 [0.70, 0.97] | 0.89 [0.76, 0.99] | 0.89 [0.79, 0.96] |
| C. fit (2) vs. partial (1), among related, AUC | 0.52 [0.26, 0.76] | 0.74 [0.51, 0.92] | 0.62 [0.36, 0.84] | 0.46 [0.24, 0.72] |
| P@10 | 0.40 | 0.60 | 0.50 | 0.50 |
| NDCG@10 | 0.73 | 0.83 | 0.77 | 0.61 |

What this supports, and what it does not:

* All text-based methods separate strong matches from the rest well above chance (task A) and find the right *domain* (task B).
* **Embedding, BM25 and RRF are statistically indistinguishable** on task A and C with this amount of data. RRF was chosen up front as the more robust choice (embeddings cope with Persian/English vocabulary mismatch, BM25 with exact terms), not because it won.
* **Telling a perfect fit from a partial fit (task C) is weak**: the intervals are wide and include chance for every method. Seniority, years of experience and the actual tools required are not understood by the ranking.
* Dropping the 18 early labels leaves only 4 strong-fit postings; the numbers stay high (task A AUC ≈ 0.95) but the intervals are too wide to conclude anything more.

## Limitations

* **One resume, one labeler, 11 strong-fit examples.** Nothing here shows the approach generalizes to other candidates.
* Seniority and years of experience are **shown, not used** in the ranking. Some top results ask for 5–6 years.
* The years-of-experience line is extracted with a regex and is missing for postings that phrase it differently; its absence does not mean "no experience required".
* The small local LLM sometimes extracts poor skill lists (noise like "Latency", duplicates, mixed Persian/English) and is unreliable at separating required from preferred skills. Do not judge a posting by the length of its "not found" list.
* Skill lookup uses a hand-written alias table plus plain text search; multi-word skills can match too loosely (e.g. "LLM Evaluation" matches on "LLM").
* e5-small reads only the first 512 tokens of each text.
* Scraped pages contained site menus and "similar job" cards. `clean.py` removes lines that repeat across more than 25% of postings and lines ending in "- آقا / - خانم". On the labeled set this changed the metrics very little; it matters mainly for readable titles and cleaner LLM input.

## Question answering over postings (RAG, v1.1)

Ask a question in Persian or English ("which postings ask for Kafka?") and get an answer that cites the posting text.

```
postings -> chunks (~900 chars, split at section headings) -> e5 "passage:" embeddings
question -> e5 "query:" + BM25 -> RRF -> top 5 chunks (at most 2 per posting)
         -> qwen2.5:7b (Ollama) returns JSON claims: {text, chunk_id, quote}
         -> code checks that each quote really appears in the cited chunk; unverified claims are dropped
```

The LLM is not trusted: a claim is shown only if its quote is found verbatim in the chunk it cites. Two small retrieval tweaks were added after looking at one question: question words ("which", "کدام", ...) are removed from the BM25 query, and at most 2 chunks per posting are returned.

**Evaluation (24 questions, written before looking at outputs, one resume-independent set):** 12 keyword questions (ground truth = text search over the postings), 8 hand-written questions (7 of the expected postings were guessed from earlier LLM summaries; retrieval agreed with them), 4 negative questions (terms that appear in no posting). This is a development set: the retrieval tweaks were judged on the same questions, so the numbers are optimistic.

| | Result |
|---|---|
| Retrieval, posting coverage in top 5 (baseline -> with tweaks) | 0.75 [0.62, 0.87] -> 0.83 [0.71, 0.92]; difference +0.08 [-0.00, +0.16], **not significant** |
| Retrieval, at least one correct posting found | 0.95 (19 of 20) |
| Questions that ran without error | 24 of 24 |
| Claims whose quote was verified | 14 of 17 (0.82) |
| Negative questions answered with "not found" | 4 of 4 |
| Cited posting correct, when the model answered | 14 of 14 (no errors seen; with n = 14 this does not rule out error rates up to ~20%) |
| Single-answer questions: correct posting cited | 7 of 8 |
| "Which postings ...?" keyword questions: mean coverage of cited postings | ~0.16 |

What the numbers do and do not say:

* Grounding works: no fabricated claim was accepted, and absent terms produced "not found".
* **The main weakness is list questions.** Retrieval brings several matching postings, but the model usually returns a single claim, so most of them are missing from the answer.
* The 3 rejected claims were format errors (several chunk ids in one field, or two quotes joined), not invented text.
* Two questions (XGBoost, Hugging Face) got "not found" although the right posting was retrieved. The cause was not investigated (the right chunk may not have been retrieved, or the model may have abstained).
* **Numeric questions fail** ("which postings ask for 6 years?", 0 of 3 found): neither embeddings nor BM25 capture numbers. Such questions need a structured table (years, military service), not text retrieval.
* "Verified" means the quote exists in the chunk, not that the claim follows from it. Reading the 14 verified claims, one did not answer the question (Airflow question answered with an unrelated sentence) and two added details (company name, field of activity) that are not in the quoted passage. Claim-versus-quote faithfulness was not graded systematically.

## Usage

```bash
pip install -r requirements.txt        # includes rank-bm25, sentence-transformers, openai (Ollama client)
ollama pull qwen2.5:3b                 # only needed for the LLM summaries

python src/import_jobs.py scraper/data/jobs.jsonl   # JSON/JSONL -> data/jobs/*.txt (dedupes)
python src/label_tool.py                            # label postings 0/1/2 (appends to data/labels.csv)
python src/evaluate_v2.py                           # AUC + bootstrap CIs, error table
python src/run.py                                   # writes reports/matches_<date>.md
python src/run.py --no-llm                          # ranking only, no Ollama

ollama pull qwen2.5:7b                              # for question answering (about 5 GB; fits a 6 GB GPU)
python src/rag_index.py                             # build chunks + embeddings (data/rag/)
python src/ask.py "which postings ask for Kafka?"  # grounded answer with verified quotes
python src/rag_eval.py                              # retrieval evaluation (needs data/rag/eval_questions.json)
python src/rag_eval_gen.py                          # generation evaluation
```

Put your resume in `data/resume.txt` (not committed). Scraped postings, labels-related caches and reports are also git-ignored.

## Layout

```
src/matcher.py       embeddings (e5), skill alias table, ranking helpers
src/clean.py         removes site boilerplate and "similar jobs" cards
src/evaluate_v2.py   scorers (embedding, BM25, skill ratio, RRF), AUC, bootstrap, error table
src/run.py           final pipeline and report
src/import_jobs.py   scraped JSON/JSONL -> text files
src/label_tool.py    terminal labeling tool (optional Ollama summary cards)
src/rag_index.py     chunking and embeddings for question answering
src/rag_retrieve.py  hybrid chunk retrieval (e5 + BM25 + RRF)
src/ask.py           grounded answering with quote verification
src/rag_eval.py, rag_eval_gen.py, rag_inspect.py   retrieval / generation evaluation and inspection
data/rag/eval_questions.json   the 24 evaluation questions
src/evaluate.py, hybrid.py, ranking.py, llm_extract.py, diagnose.py, try_section.py
                     earlier experiments, kept for history
scraper/             JobVision scraper
data/labels.csv      hand labels (file name, 0/1/2)
```

## Not done (ideas for a v2, each needs more labels to be measured)

* More labeled strong-fit postings; labels from a second person.
* Use years of experience / degree as a filter or penalty.
* Embed only the requirements and responsibilities sections; try a larger multilingual embedding model.
* A stronger LLM for extraction, with schema validation.
* Question answering: a stricter prompt (one chunk id and one quote per claim, one claim per matching posting) to fix list questions; a structured table for numeric questions; a chunk-level retrieval metric; more evaluation questions and a held-out set; systematic grading of claim-versus-quote faithfulness.

## Data note

Job postings were collected from a public job board for personal use. The scraped text is not included in this repository; respect the site's terms of use if you collect data yourself.