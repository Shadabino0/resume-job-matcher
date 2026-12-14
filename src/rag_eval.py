"""
rag_eval.py — ارزیابی بخش بازیابی (R) در RAG

اجرا (بعد از python src/rag_index.py):
    python src/rag_eval.py --k 5

فایل سؤال‌ها: data/rag/eval_questions.json  (خودت می‌نویسی، قبل از دیدن خروجی)
[
  {"q": "کدام آگهی‌ها OpenCV می‌خواهند؟", "keyword": "OpenCV"},
  {"q": "کدام آگهی Kafka می‌خواهد؟",     "keyword": "Kafka"},
  {"q": "وظایف کارشناس ارشد پردازش تصویر چیست؟", "expected_jobs": ["job_08.txt"]},
  {"q": "کدام آگهی حقوق ثابت ۵۰ میلیون وعده داده؟", "expected_jobs": []}
]

* keyword: جواب درست = همه‌ی آگهی‌هایی که این کلمه در متن تمیزشده‌شان هست (با جستجوی متنی؛ بدون LLM).
* expected_jobs: جواب دستی. لیست خالی = «جوابش در داده نیست» (سؤال منفی)؛ بازیابی را نمی‌سنجد
  و برای مرحله‌ی تولید است (باید «پیدا نشد» بگوید).

متریک‌ها (در سطح آگهی، روی k تکه‌ی بازیابی‌شده):
    coverage = (جواب‌های درستِ بازیابی‌شده) / min(تعداد جواب‌های درست، k)
    hit      = حداقل یک جواب درست بازیابی شد؟
دو پیکربندی کنار هم سنجیده می‌شود: «پایه» (بدون حذف کلمه‌های سؤالی و بدون محدودیت تکه از هر آگهی)
و «جدید». تفاوتشان با bootstrap جفتی روی سؤال‌ها گزارش می‌شود.
"""
import argparse
import json
import random
import re
from pathlib import Path

from clean import strip_boilerplate
from matcher import load_jobs
from rag_retrieve import Index

QUESTIONS = Path("data/rag/eval_questions.json")


def keyword_truth(keyword: str, jobs: dict[str, str]) -> set[str]:
    pat = re.compile(r"(?<!\w)" + re.escape(keyword.lower()) + r"(?!\w)")
    return {n for n, t in jobs.items() if pat.search(t.lower())}


def load_questions(jobs):
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    out = []
    for it in items:
        if "keyword" in it:
            exp = keyword_truth(it["keyword"], jobs)
        else:
            exp = set(it.get("expected_jobs", []))
        out.append({"q": it["q"], "expected": exp,
                   "keyword": it.get("keyword")})
    return out


def score(retrieved_jobs: set[str], expected: set[str], k: int):
    found = len(retrieved_jobs & expected)
    return found / min(len(expected), k), 1.0 if found else 0.0


def ci(values, B=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values)
                   for _ in range(n)) / n for _ in range(B))
    return means[int(B * 0.025)], means[int(B * 0.975) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    args = ap.parse_args()

    if not QUESTIONS.exists():
        raise SystemExit(
            f"فایل {QUESTIONS} وجود ندارد. آن را بساز (فرمت در بالای همین فایل نوشته شده).")
    jobs = strip_boilerplate(load_jobs(), verbose=False)
    qs = load_questions(jobs)
    scored = [q for q in qs if q["expected"]]
    negatives = [q for q in qs if not q["expected"]]
    if not scored:
        raise SystemExit(
            "هیچ سؤالی با جواب مشخص نیست. data/rag/eval_questions.json را بساز.")

    index = Index()
    configs = {"پایه": dict(max_per_job=0, drop_stopwords=False),
               "جدید": dict(max_per_job=2, drop_stopwords=True)}
    cov = {c: [] for c in configs}
    hit = {c: [] for c in configs}

    print(f"{len(scored)} سؤال با جواب مشخص، {len(negatives)} سؤال منفی (بدون جواب) | k={args.k}\n")
    for q in scored:
        row = f"{q['q'][:48]:<50} |جواب‌ها|={len(q['expected']):<3}"
        for name, cfg in configs.items():
            got = {r["job"] for r in index.retrieve(q["q"], k=args.k, **cfg)}
            c, h = score(got, q["expected"], args.k)
            cov[name].append(c)
            hit[name].append(h)
            row += f" {name}: {c:.2f}"
        print(row)

    print("\nخلاصه (میانگین و بازه‌ی ۹۵٪ bootstrap روی سؤال‌ها):")
    for name in configs:
        lo, hi = ci(cov[name])
        print(f"  {name}: coverage={sum(cov[name]) / len(scored):.2f} [{lo:.2f}, {hi:.2f}]"
              f"  hit={sum(hit[name]) / len(scored):.2f}")
    diff = [b - a for a, b in zip(cov["پایه"], cov["جدید"])]
    lo, hi = ci(diff)
    verdict = "تفاوت معنادار" if lo > 0 or hi < 0 else "تفاوتی نمی‌توان ادعا کرد"
    print(
        f"  تفاوت (جدید − پایه) در coverage: {sum(diff) / len(diff):+.2f} [{lo:+.2f}, {hi:+.2f}] → {verdict}")
    if len(scored) < 15:
        print(
            f"\nتوجه: فقط {len(scored)} سؤال؛ بازه‌ها پهن‌اند. برای نتیجه‌ی قابل اتکا حداقل ۲۰ تا ۲۵ سؤال بنویس.")


if __name__ == "__main__":
    main()
