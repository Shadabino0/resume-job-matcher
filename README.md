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

## Usage

```bash
pip install -r requirements.txt        # includes rank-bm25, sentence-transformers, openai (Ollama client)
ollama pull qwen2.5:3b                 # only needed for the LLM summaries

python src/import_jobs.py scraper/data/jobs.jsonl   # JSON/JSONL -> data/jobs/*.txt (dedupes)
python src/label_tool.py                            # label postings 0/1/2 (appends to data/labels.csv)
python src/evaluate_v2.py                           # AUC + bootstrap CIs, error table
python src/run.py                                   # writes reports/matches_<date>.md
python src/run.py --no-llm                          # ranking only, no Ollama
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

## Data note

Job postings were collected from a public job board for personal use. The scraped text is not included in this repository; respect the site's terms of use if you collect data yourself.