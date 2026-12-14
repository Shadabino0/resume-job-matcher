"""
rag_index.py — قدم ۱ از RAG: ساخت ایندکس برای پرسش و پاسخ

آگهی‌های تمیزشده -> تکه‌ها (chunks) -> بردار e5 (با پیشوند passage:)

اجرا (از ریشه‌ی پروژه، هر بار که آگهی‌ها عوض شد):
    python src/rag_index.py

خروجی:
    data/rag/chunks.json     تکه‌ها (id، آگهی، عنوان، متن، لینک)
    data/rag/embeddings.npy  یک بردار برای هر تکه

چرا تکه‌تکه؟ مدل e5-small فقط ۵۱۲ توکن اول را می‌خواند و یک بردار برای کل آگهی، جزئیات
(مثلاً «Kafka» در وسط متن) را رقیق می‌کند. تکه‌های کوچک‌تر یعنی جزئیات بازیابی‌پذیر می‌شوند.
"""
import json
import re
from pathlib import Path

import numpy as np

from clean import strip_boilerplate
from matcher import EMBED_MODEL, load_jobs

RAG_DIR = Path("data/rag")
META_FILE = Path("data/jobs_meta.json")

MAX_CHARS = 900        # حداکثر طول یک تکه (حدود ۲۰۰ تا ۳۰۰ توکن برای فارسی)
MIN_CHARS = 250        # قبل از شروع یک بخش جدید، تکه‌ی فعلی حداقل این‌قدر باشد
MERGE_BELOW = 120      # تکه‌ی آخرِ خیلی کوچک را به قبلی بچسبان
OVERLAP_LINES = 1      # وقتی به‌خاطر طول می‌شکنیم، این‌قدر خط از انتها تکرار می‌شود


def is_heading(line: str) -> bool:
    """خط کوتاهی که با «:» تمام می‌شود، مثل «وظایف و مسئولیت‌ها:»"""
    return len(line) <= 60 and line.rstrip().endswith(":")


def split_long(line: str, limit: int = MAX_CHARS) -> list[str]:
    """خطی که از limit بلندتر است را سر فاصله می‌شکند."""
    out = []
    while len(line) > limit:
        cut = line.rfind(" ", 0, limit)
        cut = cut if cut > limit // 2 else limit
        out.append(line[:cut].strip())
        line = line[cut:].strip()
    return out + ([line] if line else [])


def chunk_job(text: str) -> tuple[str, list[str]]:
    """متن یک آگهی -> (عنوان، لیست تکه‌ها). عنوان = اولین خط متن تمیزشده."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if not lines:
        return "", []
    title, body = lines[0][:90], []
    for l in lines[1:]:
        body.extend(split_long(l))

    def size(ls):
        return sum(len(x) + 1 for x in ls)

    chunks, cur = [], []
    for line in body:
        too_big = size(cur) + len(line) > MAX_CHARS
        new_section = is_heading(line) and size(cur) >= MIN_CHARS
        if cur and (too_big or new_section):
            chunks.append("\n".join(cur))
            # هم‌پوشانی فقط وقتی وسط یک بخش می‌شکنیم
            tail = [] if new_section else cur[-OVERLAP_LINES:]
            # فقط اگر هم‌پوشانی کوتاه است و با خط جدید هم در سقف جا می‌شود
            ok = tail and size(
                tail) <= MAX_CHARS // 3 and size(tail) + len(line) <= MAX_CHARS
            cur = tail if ok else []
        cur.append(line)
    if cur:
        chunks.append("\n".join(cur))
    if len(chunks) > 1 and len(chunks[-1]) < MERGE_BELOW:
        last = chunks.pop()                 # اول pop، بعد اضافه به تکه‌ی قبلی
        chunks[-1] += "\n" + last
    return title, chunks


def build_records() -> list[dict]:
    jobs = strip_boilerplate(load_jobs(), verbose=False)
    meta = json.loads(META_FILE.read_text(encoding="utf-8")
                      ) if META_FILE.exists() else {}
    records = []
    for name, text in jobs.items():
        title, parts = chunk_job(text)
        for i, part in enumerate(parts):
            records.append({
                "id": f"{Path(name).stem}#{i}",
                "job": name,
                "title": title,
                "text": part,
                "url": (meta.get(name) or {}).get("url") or (meta.get(name) or {}).get("link"),
            })
    return records


def embed_input(rec: dict) -> str:
    """عنوان آگهی را به متن تکه اضافه می‌کنیم تا هر تکه بداند از کدام آگهی است."""
    return f"passage: {rec['title']}\n{rec['text']}"


def main():
    from sentence_transformers import SentenceTransformer

    records = build_records()
    if not records:
        raise SystemExit(
            "هیچ تکه‌ای ساخته نشد: پوشه‌ی data/jobs خالی است یا بعد از تمیزکاری چیزی نمانده.")
    lens = [len(r["text"]) for r in records]
    print(f"{len(set(r['job'] for r in records))} آگهی -> {len(records)} تکه "
          f"| طول (کاراکتر): میانگین {sum(lens) // len(lens)}، بیشینه {max(lens)}")

    model = SentenceTransformer(EMBED_MODEL)
    # چک مهم: آیا تکه‌ها از ۵۱۲ توکن بیشترند؟ (اگر باشند، انتهایشان بی‌صدا بریده می‌شود)
    toks = [len(model.tokenizer(embed_input(r))["input_ids"]) for r in records]
    over = sum(t > 512 for t in toks)
    print(
        f"طول بر حسب توکن: میانگین {sum(toks) // len(toks)}، بیشینه {max(toks)}، بیش از ۵۱۲: {over}")

    emb = model.encode([embed_input(r) for r in records], normalize_embeddings=True,
                       batch_size=32, show_progress_bar=True)
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RAG_DIR / "embeddings.npy", emb)
    (RAG_DIR / "chunks.json").write_text(json.dumps(records,
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ذخیره شد: {RAG_DIR}/chunks.json و embeddings.npy")


if __name__ == "__main__":
    main()
