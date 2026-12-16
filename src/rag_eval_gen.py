
import argparse
import json
import random
import time
from pathlib import Path

from ask import DEFAULT_MODEL, answer
from clean import strip_boilerplate
from matcher import load_jobs
from rag_eval import load_questions
from rag_retrieve import Index

OUT = Path("data/rag/gen_eval.jsonl")


def job_of(chunk_id: str) -> str:
    return chunk_id.split("#")[0] + ".txt"


def ci(values, B=2000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values)
                   for _ in range(n)) / n for _ in range(B))
    return means[int(B * 0.025)], means[int(B * 0.975) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--num-ctx", type=int, default=4096)
    args = ap.parse_args()

    jobs = strip_boilerplate(load_jobs(), verbose=False)
    questions = load_questions(jobs)
    index = Index()
    OUT.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    n_ver = n_rej = 0
    with open(OUT, "w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            res = answer(index, q["q"], args.k, None, args.model, args.num_ctx)
            ver, rej = res["verified"], res["rejected"]
            cited = {job_of(c["chunk_id"]) for c in ver}
            exp = q["expected"]
            row = {"q": q["q"], "negative": not exp, "error": res["error"], "answered": bool(ver),
                   "n_verified": len(ver), "n_rejected": len(rej), "cited": sorted(cited)}
            if exp and cited:
                row["precision"] = len(cited & exp) / len(cited)
            if exp:
                row["coverage"] = len(cited & exp) / min(len(exp), args.k)
            rows.append(row)
            if not res["error"]:
                n_ver += len(ver)
                n_rej += len(rej)
            f.write(json.dumps({**row, "expected": sorted(exp), "claims": ver, "rejected_claims": rej,
                                "raw": res["raw"], "seconds": round(res["seconds"], 1)},
                               ensure_ascii=False) + "\n")
            tag = "منفی" if not exp else f"cov={row['coverage']:.2f}"
            print(f"[{i:>2}/{len(questions)}] {q['q'][:46]:<48} {tag:<9} "
                  f"تأییدشده={len(ver)} ردشده={len(rej)} ({time.perf_counter() - t0:.0f}s)"
                  + (f"  خطا: {res['error']}" if res["error"] else ""))

    ok = [r for r in rows if not r["error"]]
    pos = [r for r in ok if not r["negative"]]
    neg = [r for r in ok if r["negative"]]
    print(
        f"\nسؤال‌های بدون خطا: {len(ok)} از {len(rows)}  (خطا = Ollama خاموش یا JSON خراب)")
    if n_ver + n_rej:
        print(
            f"نرخ تأیید ارجاع (سطح ادعا): {n_ver}/{n_ver + n_rej} = {n_ver / (n_ver + n_rej):.2f}")
    if pos:
        cov = [r["coverage"] for r in pos]
        lo, hi = ci(cov)
        print(
            f"سؤال‌های مثبت ({len(pos)}): coverage آگهی‌های ارجاع‌شده = {sum(cov) / len(cov):.2f} [{lo:.2f}, {hi:.2f}]")
        pr = [r["precision"] for r in pos if "precision" in r]
        if pr:
            lo, hi = ci(pr)
            print(f"   precision آگهی (فقط وقتی جواب داده) = {sum(pr) / len(pr):.2f} [{lo:.2f}, {hi:.2f}]"
                  f"   | بی‌جواب ماند: {sum(not r['answered'] for r in pos)} از {len(pos)}")
    if neg:
        good = sum(not r["answered"] for r in neg)
        print(
            f"سؤال‌های منفی ({len(neg)}): درست «پیدا نشد» گفت در {good} مورد؛ ادعای (بی‌پایه) ساخت در {len(neg) - good} مورد")
        for r in neg:
            if r["answered"]:
                print(f"   ادعا برای سؤال منفی: {r['q']}  ← {r['cited']}")
    print(f"\nجزئیات و ادعاها: {OUT}")
    print("قدم بعد: حدود ۱۰ ادعا از این فایل را بخوان و بنویس نقل‌قول واقعاً ادعا را پشتیبانی می‌کند یا نه.")


if __name__ == "__main__":
    main()
