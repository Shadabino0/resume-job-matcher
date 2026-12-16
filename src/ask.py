"""
ask.py — قدم ۲ از RAG: پاسخ مستند به سؤال درباره‌ی آگهی‌ها

جریان: سؤال -> بازیابی k تکه (rag_retrieve) -> LLM (Ollama) -> بررسی ارجاع‌ها با کد

LLM باید خروجی JSON بدهد: هر ادعا = متن + شناسه‌ی تکه + نقل‌قول عیناً کپی‌شده از همان تکه.
کد بررسی می‌کند نقل‌قول واقعاً داخل همان تکه هست. ادعایی که تأیید نشود در جواب نمی‌آید.

اجرا (Ollama روشن، بعد از python src/rag_index.py):
    python src/ask.py "کدام آگهی‌ها Kafka می‌خواهند؟"
    python src/ask.py "وظایف این شغل چیست؟" --job job_08.txt
    python src/ask.py "..." --show-chunks        # ببین چه تکه‌هایی به مدل داده شد
"""
import argparse
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from rag_retrieve import Index

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:7b"
LOG_FILE = Path("data/rag/ask_log.jsonl")

SYSTEM = """You answer questions about job postings using ONLY the excerpts provided by the user.
Return ONLY a JSON object of this form:
{"found": true or false,
 "claims": [{"text": "one factual statement, written in Persian",
             "chunk_id": "the id of the excerpt that supports it, e.g. job_08#1",
             "quote": "words copied EXACTLY, character for character, from that excerpt (max 15 words); do not translate or fix them"}]}
Rules:
- Every claim must be directly supported by one excerpt. Never use outside knowledge and never guess.
- If the question asks WHICH postings (a list), give ONE claim for EACH different posting in the excerpts that matches,
  naming its job title in the claim text. Do not stop after the first match.
- If the excerpts do not contain the answer, return {"found": false, "claims": []}.
- At most 6 claims."""


# ───────────── بررسی ارجاع‌ها (بدون LLM) ─────────────
def norm(s: str) -> str:
    """یکسان‌سازی برای مقایسه: نیم‌فاصله، ی/ک عربی، فاصله‌های تکراری، حروف بزرگ و کوچک."""
    s = str(s).replace("\u200c", " ").replace("ي", "ی").replace("ك", "ک")
    return re.sub(r"\s+", " ", s).strip().lower()


def verify(claims, chunks):
    """ادعاها را به (تأییدشده، ردشده) تقسیم می‌کند. شرط تأیید: شناسه بین تکه‌های داده‌شده باشد
    و نقل‌قول (حداقل ۸ حرف) عیناً داخل همان تکه بیاید."""
    texts = {c["id"]: norm(f"{c['title']}\n{c['text']}") for c in chunks}
    ok, bad = [], []
    for c in claims if isinstance(claims, list) else []:
        if not isinstance(c, dict):
            continue
        q = norm(c.get("quote", ""))
        if c.get("chunk_id") in texts and len(q) >= 8 and q in texts[c["chunk_id"]]:
            ok.append(c)
        else:
            bad.append(c)
    return ok, bad


# ───────────── تماس با Ollama ─────────────
def build_user_message(question: str, chunks: list[dict]) -> str:
    ex = "\n\n".join(
        f"[{c['id']}] ({c['title']})\n{c['text']}" for c in chunks)
    return f"EXCERPTS:\n{ex}\n\nQUESTION: {question}"


def call_ollama(model: str, system: str, user: str, num_ctx: int) -> tuple[str, int]:
    """برمی‌گرداند (متن پاسخ، تعداد توکن پرامپت). اگر تعداد توکن‌ها به num_ctx برسد، Ollama بی‌صدا می‌برد."""
    body = json.dumps({
        "model": model, "stream": False, "format": "json",
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        # num_ctx صریح؛ پیش‌فرض Ollama کوچک است
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }).encode("utf-8")
    req = urllib.request.Request(OLLAMA_URL, data=body, headers={
                                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        data = json.loads(r.read().decode("utf-8"))
    return data["message"]["content"], int(data.get("prompt_eval_count") or 0)


def answer(index: Index, question: str, k: int, job, model: str, num_ctx: int) -> dict:
    chunks = index.retrieve(question, k=k, job=job)
    raw, claims, error, prompt_tokens = "", [], None, 0
    t0 = time.perf_counter()
    try:
        raw, prompt_tokens = call_ollama(
            model, SYSTEM, build_user_message(question, chunks), num_ctx)
        data = json.loads(raw)
        claims = data.get("claims", []) if data.get("found") else []
    except (urllib.error.URLError, ConnectionError):
        error = "اتصال به Ollama ممکن نشد. آیا Ollama روشن است و مدل pull شده؟"
    except (json.JSONDecodeError, AttributeError):
        error = "خروجی مدل JSON معتبر نبود."
    ok, bad = verify(claims, chunks)
    return {"question": question, "chunks": chunks, "raw": raw, "verified": ok, "rejected": bad, "error": error,
            "prompt_tokens": prompt_tokens, "num_ctx": num_ctx, "seconds": time.perf_counter() - t0}


def log(res: dict):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"question": res["question"], "chunk_ids": [c["id"] for c in res["chunks"]],
           "verified": res["verified"], "rejected": res["rejected"], "raw": res["raw"], "error": res["error"],
           "prompt_tokens": res["prompt_tokens"], "seconds": round(res["seconds"], 1)}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--job", default=None,
                    help="فقط در همین آگهی، مثلاً job_08.txt")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--num-ctx", type=int, default=4096)
    ap.add_argument("--show-chunks", action="store_true")
    args = ap.parse_args()

    res = answer(Index(), args.question, args.k,
                 args.job, args.model, args.num_ctx)
    log(res)

    if args.show_chunks:
        print("تکه‌های داده‌شده به مدل:")
        for c in res["chunks"]:
            print(f"  [{c['id']}] {c['title']}")
        print()
    if res["error"]:
        print("خطا:", res["error"])
        if res["raw"]:
            print("خروجی خام مدل:", res["raw"][:300])
        return

    if not res["verified"]:
        print("در آگهی‌های بازیابی‌شده جواب مستندی پیدا نشد.")
    for c in res["verified"]:
        print(f"- {c['text']}  [{c['chunk_id']}]")
        print(f"    «{c['quote']}»")
    if res["rejected"]:
        print(
            f"\n({len(res['rejected'])} ادعای مدل حذف شد چون ارجاعش تأیید نشد (نقل‌قول در تکه‌ی ذکرشده نبود یا خیلی کوتاه بود).)")

    urls = {c["id"]: c.get("url") for c in res["chunks"]}
    cited = sorted({c["chunk_id"].split("#")[0] for c in res["verified"]})
    if cited:
        print("\nمنابع:", "، ".join(cited))
        for c in res["verified"]:
            if urls.get(c["chunk_id"]):
                print("  ", urls[c["chunk_id"]])
                break
    print(
        f"\n(پاسخ فقط از {len(res['chunks'])} تکه‌ی بازیابی‌شده ساخته شد؛ برای سؤال‌های شمارشی یا «همه‌ی آگهی‌ها» قابل اتکا نیست.)")
    print(
        f"(زمان: {res['seconds']:.1f} ثانیه | توکن پرامپت: {res['prompt_tokens']} از {res['num_ctx']})")
    if res["prompt_tokens"] >= 0.9 * res["num_ctx"]:
        print("هشدار: پرامپت به سقف پنجره‌ی context نزدیک است و Ollama ممکن است بخشی از تکه‌ها را بریده باشد. "
              "--k را کمتر کن یا --num-ctx را بیشتر.")


if __name__ == "__main__":
    main()
