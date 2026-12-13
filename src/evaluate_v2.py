"""
evaluate_v2.py — ارزیابی روش‌های تطبیق رزومه و آگهی

اجرا (از ریشه‌ی پروژه، بدون هیچ آرگومانی):
    python src/evaluate_v2.py

نیازمندی: pip install rank-bm25
ساختار: داده -> scorerها -> متریک‌ها -> bootstrap -> جدول خطا
هر روش جدید = یک تابع جدید که {اسم آگهی: امتیاز} برمی‌گرداند.
"""
import random
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from clean import strip_boilerplate
from evaluate import load_labels, ndcg_at_k, precision_at_k
from matcher import extract_skills, load_jobs, rank_jobs

K = 10                                                   # برای P@K و NDCG@K
BOOTSTRAP_B = 1000                                       # تعداد نمونه‌گیری مجدد
# برچسب‌های قدیمی (مشکوک به سوگیری)
OLD_18 = {f"job_{i:02d}.txt" for i in range(1, 19)}


# ───────────────────────── داده ─────────────────────────
def load_data():
    labels = load_labels()
    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    # همه‌ی آگهی‌ها (بدون قالب سایت)، برای آمار کلمات BM25
    all_jobs = strip_boilerplate(load_jobs())
    jobs = {n: t for n, t in all_jobs.items() if n in labels}
    return resume, jobs, all_jobs, {n: labels[n] for n in jobs}


# ───────────────────────── scorerها ─────────────────────────
# هر scorer: (resume, jobs, all_jobs) -> {job: score}؛ امتیاز بالاتر = مناسب‌تر
def score_embedding(resume, jobs, all_jobs):
    return {r["job"]: r["score"] for r in rank_jobs(resume, jobs)}


def score_skill_ratio(resume, jobs, all_jobs):
    """چند درصد مهارت‌های آگهی را رزومه دارد."""
    mine = extract_skills(resume)
    out = {}
    for n, t in jobs.items():
        js = extract_skills(t)
        out[n] = len(js & mine) / len(js) if js else 0.0
    return out


def tok(text):
    return re.findall(r"\w+", text.lower())


def score_bm25(resume, jobs, all_jobs):
    # آمار کلمات (IDF) از همه‌ی آگهی‌ها؛ ارزیابی فقط روی برچسب‌خورده‌ها
    bm = BM25Okapi([tok(t) for t in all_jobs.values()])
    s = dict(zip(all_jobs, bm.get_scores(tok(resume))))
    return {n: float(s[n]) for n in jobs}


def to_ranks(score):
    """رتبه ۱ = بهترین. امتیازهای مساوی میانگین رتبه می‌گیرند (نه ترتیب فایل)."""
    order = sorted(score, key=lambda n: -score[n])
    ranks, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and score[order[j + 1]] == score[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def fuse_rrf(*score_dicts, k=60):
    """Reciprocal Rank Fusion: ترکیب فقط بر اساس رتبه‌ها."""
    rs = [to_ranks(s) for s in score_dicts]
    return {n: sum(1 / (k + r[n]) for r in rs) for n in rs[0]}


# ───────────────────────── متریک‌ها ─────────────────────────
def auc(score, labels, names, min_pos):
    """احتمال اینکه یک آگهی «مثبت» (label >= min_pos) بالاتر از یک «منفی» بنشیند.
    ۰.۵ = شانس، ۱.۰ = کامل. تساوی نصف برد حساب می‌شود. None اگر مثبت یا منفی نباشد."""
    pos = [score[n] for n in names if labels[n] >= min_pos]
    neg = [score[n] for n in names if labels[n] < min_pos]
    if not pos or not neg:
        return None
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))


def topk_metrics(score, labels, k, trials=200, seed=0):
    """P@k و NDCG@k؛ تساوی‌ها را چند بار تصادفی می‌شکنیم و میانگین می‌گیریم."""
    rng = random.Random(seed)
    p = n = 0.0
    for _ in range(trials):
        order = sorted(score, key=lambda x: (-score[x], rng.random()))
        p += precision_at_k(order, labels, k)
        n += ndcg_at_k(order, labels, k)
    return p / trials, n / trials


def ci(values, lo=2.5, hi=97.5):
    v = sorted(values)
    return v[int(len(v) * lo / 100)], v[max(int(len(v) * hi / 100) - 1, 0)]


def bootstrap(methods, labels, pool, min_pos, B=BOOTSTRAP_B, seed=0):
    """AUC هر روش روی B نمونه‌ی مجدد از آگهی‌ها. همه‌ی روش‌ها روی نمونه‌های یکسان
    سنجیده می‌شوند، پس تفاوت‌شان را می‌شود جفت‌جفت حساب کرد (paired bootstrap)."""
    rng = random.Random(seed)
    res = {m: [] for m in methods}
    for _ in range(B):
        sample = [rng.choice(pool) for _ in pool]
        if len({labels[n] >= min_pos for n in sample}) < 2:
            continue
        for m, s in methods.items():
            res[m].append(auc(s, labels, sample, min_pos))
    return res


# ───────────────────────── گزارش ─────────────────────────
TASKS = [
    # (عنوان, فیلتر آگهی‌ها (حداقل برچسب), مثبت = برچسب >= این عدد)
    ("A) آگهی خوب (۲) در برابر بقیه", 0, 2),
    ("B) حوزه‌ی مرتبط (۱ و ۲) در برابر نامرتبط (۰)", 0, 1),
    ("C) فقط بین مرتبط‌ها: تناسب کامل (۲) در برابر متوسط (۱)", 1, 2),
]
PAIRS = [("embedding", "bm25"), ("embedding", "skill_ratio"), ("rrf_emb_bm25", "embedding"),
         ("rrf_emb_bm25", "bm25")]


def report_tasks(methods, labels):
    for title, pool_min, min_pos in TASKS:
        pool = [n for n in labels if labels[n] >= pool_min]
        npos = sum(labels[n] >= min_pos for n in pool)
        print(f"\n{title}   (مثبت: {npos} | منفی: {len(pool) - npos})")
        if npos < 3 or len(pool) - npos < 3:
            print("   داده‌ی کافی نیست؛ رد شد.")
            continue
        res = bootstrap(methods, labels, pool, min_pos)
        for m, s in methods.items():
            lo, hi = ci(res[m])
            print(
                f"   {m:<15} AUC={auc(s, labels, pool, min_pos):.2f}  بازه‌ی ۹۵٪: [{lo:.2f}, {hi:.2f}]")
        for a, b in PAIRS:
            diff = [x - y for x, y in zip(res[a], res[b])]
            lo, hi = ci(diff)
            verdict = "تفاوت معنادار" if lo > 0 or hi < 0 else "تفاوتی نمی‌توان ادعا کرد"
            print(f"   تفاوت {a} − {b}: [{lo:+.2f}, {hi:+.2f}]  → {verdict}")


def report_topk(methods, labels):
    print(f"\nمتریک‌های رتبه‌ی بالا (K={K}) — خط پایه‌ی تصادفی: "
          f"P@{K}≈{sum(v == 2 for v in labels.values()) / len(labels):.2f}")
    for m, s in methods.items():
        p, nd = topk_metrics(s, labels, K)
        print(f"   {m:<15} P@{K}={p:.2f}  NDCG@{K}={nd:.2f}")


def error_table(methods, labels):
    ranks = {m: to_ranks(s) for m, s in methods.items()}
    print("\nجدول خطا (رتبه ۱ = بهترین). دنبال برچسب ۲ با رتبه‌ی بد و برچسب ۰ با رتبه‌ی خوب بگرد:")
    print(f"   {'job':<14}{'label':<7}" + "".join(f"{m:<15}" for m in methods))
    for n in sorted(labels, key=lambda x: (-labels[x], min(r[x] for r in ranks.values()))):
        if labels[n] == 0 and min(r[n] for r in ranks.values()) > 15:
            continue                         # برچسب ۰ که واقعاً پایین آمده، جالب نیست
        print(f"   {n:<14}{labels[n]:<7}" +
              "".join(f"{ranks[m][n]:<15.0f}" for m in methods))


def build_methods(resume, jobs, all_jobs):
    m = {
        "embedding": score_embedding(resume, jobs, all_jobs),
        "skill_ratio": score_skill_ratio(resume, jobs, all_jobs),
        "bm25": score_bm25(resume, jobs, all_jobs),
    }
    m["rrf_emb_bm25"] = fuse_rrf(m["embedding"], m["bm25"])
    return m


def main():
    resume, jobs, all_jobs, labels = load_data()
    dist = {k: sum(v == k for v in labels.values()) for k in (0, 1, 2)}
    print(f"آگهی‌های برچسب‌خورده: {len(labels)} | توزیع برچسب: {dist}")

    methods = build_methods(resume, jobs, all_jobs)
    print("\n" + "=" * 20 + " همه‌ی برچسب‌ها " + "=" * 20)
    report_tasks(methods, labels)
    report_topk(methods, labels)
    error_table(methods, labels)

    # تست استحکام: بدون ۱۸ برچسب قدیمی که بعد از دیدن خروجی مدل زده شده بودند
    new_jobs = {n: t for n, t in jobs.items() if n not in OLD_18}
    new_labels = {n: labels[n] for n in new_jobs}
    if len(new_jobs) < len(jobs):
        print("\n" + "=" * 12 + " تست استحکام: بدون ۱۸ برچسب قدیمی " + "=" * 12)
        print(f"آگهی‌ها: {len(new_labels)}")
        report_tasks(build_methods(resume, new_jobs, all_jobs), new_labels)


if __name__ == "__main__":
    main()
