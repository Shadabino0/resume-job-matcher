import json
from pathlib import Path

from hybrid import extract_all

CACHE = Path("data/extracted")


def job_skills(name: str, text: str) -> set[str]:
    """مهارت‌های آگهی را می‌دهد. نتیجه را یک بار حساب و در فایل ذخیره می‌کند."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{name}.json"
    if f.exists():
        return set(json.loads(f.read_text(encoding="utf-8")))
    skills = extract_all(text)
    f.write_text(json.dumps(sorted(skills), ensure_ascii=False),
                 encoding="utf-8")
    return skills
