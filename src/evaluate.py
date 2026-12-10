import csv
import math
import random
from pathlib import Path

from matcher import load_jobs, rank_jobs

K = 3  # روی K آگهی برتر می‌سنجیم


def load_labels(path: str = "data/labels.csv") -> dict[str, int]:
    labels = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            value = row["label"].strip()
            if value:  # آگهی‌هایی که هنوز برچسب نخورده‌اند رد می‌شوند
                labels[row["job"].strip()] = int(value)
    return labels


def precision_at_k(ranked, labels, k):
    """از k آگهی برتر، چه نسبتی واقعاً «مناسب» (برچسب ۲) بودند؟"""
    return sum(labels[j] == 2 for j in ranked[:k]) / k


def ndcg_at_k(ranked, labels, k):
    """مثل precision ولی ترتیب و درجه‌ی تناسب را هم می‌سنجد (۱ = ایده‌آل)."""
    dcg = sum(labels[j] / math.log2(i + 2) for i, j in enumerate(ranked[:k]))
    ideal = sorted(labels.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def main():
    labels = load_labels()
    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    jobs = {n: t for n, t in load_jobs().items() if n in labels}

    results = rank_jobs(resume, jobs)
    by_embedding = [r["job"] for r in results]
    by_skills = [
        r["job"] for r in sorted(results, key=lambda r: (-len(r["matched"]), len(r["missing"])))
    ]

    # رتبه‌بندی تصادفی: میانگین ۱۰۰۰ بار shuffle
    names = list(jobs)
    rng = random.Random(42)
    p_sum = n_sum = 0.0
    for _ in range(1000):
        rng.shuffle(names)
        p_sum += precision_at_k(names, labels, K)
        n_sum += ndcg_at_k(names, labels, K)

    print(f"تعداد آگهی برچسب‌خورده: {len(jobs)}")
    print(f"{'روش':<22}{'P@' + str(K):<10}{'NDCG@' + str(K)}")
    print(f"{'تصادفی':<22}{p_sum / 1000:<10.2f}{n_sum / 1000:.2f}")
    for title, order in [("مهارت مشترک", by_skills), ("embedding", by_embedding)]:
        print(
            f"{title:<22}{precision_at_k(order, labels, K):<10.2f}{ndcg_at_k(order, labels, K):.2f}")


if __name__ == "__main__":
    main()
