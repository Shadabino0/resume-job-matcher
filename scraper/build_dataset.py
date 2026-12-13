"""
تبدیل فایل‌های ads/ad_XXX.txt به یک فایل JSONL تمیز برای پروژه‌ی RAG.

اجرا:  python build_dataset.py
خروجی: data/jobs.jsonl  (هر آگهی یک خط)
"""
import json
import re
from pathlib import Path

ADS_DIR = Path("ads")
OUT_FILE = Path("data/jobs.jsonl")
MIN_LENGTH = 200   # آگهی‌های خیلی کوتاه (احتمالاً خراب) حذف می‌شن


def clean(text):
    text = text.replace("ي", "ی").replace("ك", "ک")   # یکدست‌سازی ی/ک عربی
    text = re.sub(r"[ \t]+", " ", text)                 # فاصله‌های اضافه
    text = re.sub(r"\n{3,}", "\n\n", text)              # خط خالی اضافه
    return text.strip()


def main():
    OUT_FILE.parent.mkdir(exist_ok=True)
    seen_urls = set()
    count = 0

    with OUT_FILE.open("w", encoding="utf-8") as out:
        for f in sorted(ADS_DIR.glob("ad_*.txt")):
            raw = f.read_text(encoding="utf-8")
            parts = raw.split("\n", 1)
            url = parts[0].strip()
            body = clean(parts[1]) if len(parts) > 1 else ""

            if url in seen_urls or len(body) < MIN_LENGTH:
                continue
            seen_urls.add(url)

            record = {
                "id": f.stem,        # مثلاً ad_001
                "url": url,
                "text": body,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(f"{count} آگهی در {OUT_FILE} ذخیره شد.")


if __name__ == "__main__":
    main()
