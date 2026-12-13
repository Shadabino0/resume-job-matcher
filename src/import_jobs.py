"""
وارد کردن آگهی‌های اسکرپ‌شده (JSON) به پروژه.

کاری که می‌کند:
  1. JSON را می‌خواند (لیست از آگهی‌ها، یا dict که داخلش لیست است، یا JSONL)
  2. متن آگهی را از فیلدهای شناخته‌شده می‌سازد
  3. آگهی‌های تکراری و خراب (خیلی کوتاه) را کنار می‌گذارد
  4. هر آگهی را به شکل data/jobs/job_XXX.txt می‌نویسد (شماره‌ها بعد از job_018)
  5. data/jobs_meta.json را می‌سازد (عنوان، شرکت، لینک، ...)
  6. data/labeling_sheet.csv را می‌سازد: ترتیب تصادفی، ستون label خالی

اجرا (از ریشه‌ی پروژه):
  python import_jobs.py data/raw_jobs.json
  python import_jobs.py data/raw_jobs.json --text-fields title description requirements
"""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

JOBS_DIR = Path("data/jobs")
META_FILE = Path("data/jobs_meta.json")
SHEET_FILE = Path("data/labeling_sheet.csv")

# اگر --text-fields ندهی، از این فیلدها (به همین ترتیب) هرکدام که بود استفاده می‌شود
DEFAULT_TEXT_FIELDS = ["title", "company", "location", "description",
                       "requirements", "responsibilities", "qualifications",
                       "skills", "benefits", "body", "content", "text"]
META_FIELDS = ["title", "company", "location", "url", "link", "source", "date"]
MIN_CHARS = 300  # کوتاه‌تر از این معمولاً یعنی اسکرپ خراب شده


def load_raw(path: Path) -> list[dict]:
    raw = path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:  # شاید JSONL باشد
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if isinstance(data, list):
        return data
    if isinstance(data, dict):  # {"jobs": [...]} یا {"results": [...]}
        for v in data.values():
            if isinstance(v, list) and v and isinstance(v[0], dict):
                return v
    raise ValueError("ساختار JSON را نشناختم؛ یک نمونه‌اش را برای من بفرست.")


def to_text(value) -> str:
    """مقدار هر فیلد ممکن است str، list یا dict باشد."""
    if value is None:
        return ""
    if isinstance(value, list):
        return "\n".join(f"- {to_text(v)}" for v in value)
    if isinstance(value, dict):
        return "\n".join(f"{k}: {to_text(v)}" for k, v in value.items())
    return str(value)


def clean(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)       # تگ‌های HTML باقی‌مانده
    text = re.sub(r"[ \t\u00a0]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()


def build_text(item: dict, fields: list[str]) -> str:
    parts = []
    for f in fields:
        val = clean(to_text(item.get(f)))
        if val:
            parts.append(val)
    return "\n\n".join(parts)


def fingerprint(text: str) -> str:
    norm = re.sub(r"\W+", "", text.lower())
    return hashlib.md5(norm.encode("utf-8")).hexdigest()


def next_index() -> int:
    nums = [int(m.group(1)) for p in JOBS_DIR.glob("job_*.txt")
            if (m := re.match(r"job_(\d+)\.txt", p.name))]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_file")
    ap.add_argument("--text-fields", nargs="+", default=None)
    args = ap.parse_args()

    items = load_raw(Path(args.json_file))
    print(f"تعداد رکورد در JSON: {len(items)}")
    print("فیلدهای رکورد اول:", list(items[0].keys()))

    fields = args.text_fields or [
        f for f in DEFAULT_TEXT_FIELDS if f in items[0]]
    if not fields:
        raise SystemExit(
            "هیچ فیلد متنی‌ای پیدا نشد؛ با --text-fields مشخص کن.")
    print("فیلدهای متن آگهی:", fields)

    JOBS_DIR.mkdir(parents=True, exist_ok=True)
    seen = {fingerprint(p.read_text(encoding="utf-8"))
            for p in JOBS_DIR.glob("*.txt")}  # شامل ۱۸ آگهی قبلی
    meta = json.loads(META_FILE.read_text(encoding="utf-8")
                      ) if META_FILE.exists() else {}

    idx, added, short, dup = next_index(), [], 0, 0
    for item in items:
        text = build_text(item, fields)
        if len(text) < MIN_CHARS:
            short += 1
            continue
        fp = fingerprint(text)
        if fp in seen:
            dup += 1
            continue
        seen.add(fp)
        name = f"job_{idx:03d}.txt"
        (JOBS_DIR / name).write_text(text, encoding="utf-8")
        meta[name] = {k: item[k] for k in META_FIELDS if k in item}
        added.append(name)
        idx += 1

    META_FILE.write_text(json.dumps(meta, ensure_ascii=False, indent=1),
                         encoding="utf-8")

    # برگه‌ی برچسب‌گذاری: ترتیب تصادفی تا ترتیب اسکرپ روی قضاوتت اثر نگذارد
    random.Random(7).shuffle(added)
    with open(SHEET_FILE, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        for n in added:
            first_line = (
                JOBS_DIR / n).read_text(encoding="utf-8").split("\n")[0][:80]
            w.writerow([n, meta[n].get("title") or first_line, ""])

    print(f"\nاضافه شد: {len(added)} | خیلی کوتاه: {short} | تکراری: {dup}")
    print(f"برگه‌ی برچسب‌گذاری: {SHEET_FILE}")


if __name__ == "__main__":
    main()
