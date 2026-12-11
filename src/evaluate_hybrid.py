from pathlib import Path

from sentence_transformers import SentenceTransformer

from evaluate import K, load_labels, ndcg_at_k, precision_at_k
from matcher import EMBED_MODEL, extract_skills, load_jobs
from ranking import job_skills


def minmax(values):
    lo, hi = min(values), max(values)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in values]


def mrr(order, labels):
    """۱ تقسیم بر رتبه‌ی اولین آگهی «مناسب»؛ هر چه آگهی خوب بالاتر باشد بیشتر است."""
    for i, j in enumerate(order, 1):
        if labels[j] == 2:
            return 1 / i
    return 0.0


def main():
    labels = load_labels()
    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    jobs = {n: t for n, t in load_jobs().items() if n in labels}
    names = list(jobs)

    # امتیاز ۱: شباهت معنایی (embedding)
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(
        [f"query: {resume}"] + [f"passage: {jobs[n]}" for n in names],
        normalize_embeddings=True,
    )
    sim = [float(x) for x in emb[1:] @ emb[0]]

    # امتیاز ۲: چند درصد مهارت‌های آگهی را من دارم
    mine = extract_skills(resume)
    print("مهارت‌های رزومه:", sorted(mine))

    overlap = []        # با استخراج ترکیبی (قواعد + LLM)
    rule_overlap = []   # فقط با لیست ثابت (برای جدا کردن اثر LLM)
    for n in names:
        js = job_skills(n, jobs[n])
        overlap.append(len(js & mine) / len(js) if js else 0.0)
        rs = extract_skills(jobs[n])
        rule_overlap.append(len(rs & mine) / len(rs) if rs else 0.0)

    # امتیاز ۳: ترکیب (هر دو بعد از نرمال‌سازی)
    combined = [0.5 * a + 0.5 * b for a,
                b in zip(minmax(sim), minmax(overlap))]

    print(
        f"تعداد آگهی: {len(names)} | امتیازهای مهارت یکتا: {len(set(overlap))} از {len(names)}")
    methods = [
        ("embedding", sim),
        ("مهارت (فقط لیست)", rule_overlap),
        ("مهارت (ترکیبی)", overlap),
        ("ترکیب", combined),
    ]
    print(f"{'روش':<18}{'P@3':<7}{'NDCG@3':<9}{'NDCG@5':<9}MRR")
    for title, scores in methods:
        order = [n for _, n in sorted(zip(scores, names), key=lambda t: -t[0])]
        print(f"{title:<18}{precision_at_k(order, labels, K):<7.2f}"
              f"{ndcg_at_k(order, labels, K):<9.2f}{ndcg_at_k(order, labels, 5):<9.2f}{mrr(order, labels):.2f}")
        print("   پنج‌تای اول:", [
              (n.replace('.txt', ''), labels[n]) for n in order[:5]])


if __name__ == "__main__":
    main()
