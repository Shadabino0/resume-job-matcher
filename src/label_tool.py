"""
ابزار برچسب‌گذاری سریع آگهی‌ها (کارت خلاصه + یک کلید).

هر بار یک آگهی نشان می‌دهد:
  - یک کارت خلاصه که Ollama می‌سازد (عنوان، سطح، سابقه، مهارت‌های اصلی)
  - ابتدای متن اصلی آگهی (کارت ممکن است اشتباه کند؛ قضاوت با متن اصلی است)
شما فقط یکی از این‌ها را می‌زنید:
  2 = عالی   1 = متوسط   0 = نامرتبط   s = رد کن   f = متن کامل را ببین   q = خروج
هر برچسب همان لحظه به data/labels.csv اضافه می‌شود؛ هر وقت خواستی ببند و بعداً ادامه بده.
آگهی‌هایی که قبلاً برچسب خورده‌اند دوباره نشان داده نمی‌شوند.

اجرا (از ریشه‌ی پروژه، با Ollama روشن):
  python src/label_tool.py            # ۵۰ آگهی بعدی
  python src/label_tool.py --n 20     # ۲۰ تا
  python src/label_tool.py --no-card  # بدون Ollama، فقط متن
"""
import argparse
import csv
import json
import random
from pathlib import Path

JOBS_DIR = Path("data/jobs")
LABELS = Path("data/labels.csv")
CARDS_DIR = Path("data/cards")
DEFAULT_MODEL = "qwen2.5:3b"

RUBRIC = """معیار:  2 = حوزه، مهارت‌های اصلی و سطح مناسب است؛ اگر الان اپلای کنم شانس واقعی دارم
         1 = حوزه نزدیک است ولی یک مشکل جدی هست (سطح/سابقه یا نیمی از مهارت‌های اصلی)
         0 = حوزه‌ی دیگر یا به درد من نمی‌خورد"""

PROMPT = """Read this job posting and return ONLY a JSON object with keys:
"title" (job title), "seniority" (intern/junior/mid/senior/lead/unknown),
"years_required" (a number or "unknown"), "main_skills" (list of at most 8 required skills),
"summary" (one short sentence about what the person will do).
Use only information present in the posting. Do not guess.

POSTING:
"""


def read_labeled() -> set[str]:
    if not LABELS.exists():
        return set()
    with open(LABELS, encoding="utf-8-sig", newline="") as f:
        return {r["job"].strip() for r in csv.DictReader(f)
                if (r.get("label") or "").strip() != ""}


def append_label(job: str, label: int):
    new_file = not LABELS.exists()
    # اگر فایل قبلی به newline ختم نشده باشد، ردیف جدید به آخرین خط می‌چسبد
    needs_nl = False
    if not new_file and LABELS.stat().st_size > 0:
        with open(LABELS, "rb") as f:
            f.seek(-1, 2)
            needs_nl = f.read(1) not in (b"\n", b"\r")
    with open(LABELS, "a", encoding="utf-8", newline="") as f:
        if new_file:
            f.write("job,label\n")
        elif needs_nl:
            f.write("\n")
        f.write(f"{job},{label}\n")


def make_card(name: str, text: str, model: str):
    cache = CARDS_DIR / f"{name}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from openai import OpenAI  # همان کلاینتی که llm_extract.py استفاده می‌کند
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT + text[:6000]}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    card = json.loads(resp.choices[0].message.content)
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(card, ensure_ascii=False,
                     indent=1), encoding="utf-8")
    return card


def show(name: str, text: str, card, i: int, total: int):
    print("\n" + "=" * 70)
    print(f"[{i}/{total}]  {name}")
    print("-" * 70)
    if card:
        skills = card.get("main_skills", [])
        skills = ", ".join(skills) if isinstance(skills, list) else skills
        print(f"عنوان : {card.get('title')}")
        print(
            f"سطح   : {card.get('seniority')}   |   سابقه: {card.get('years_required')}")
        print(f"مهارت : {skills}")
        print(f"خلاصه : {card.get('summary')}")
        print("-" * 70)
    print("ابتدای متن اصلی:\n" + text[:700].strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-card", action="store_true")
    args = ap.parse_args()

    done = read_labeled()
    todo = [p for p in sorted(JOBS_DIR.glob("*.txt")) if p.name not in done]
    # ترتیب ثابت و تصادفی: ادامه دادن بعداً مشکلی ندارد
    random.Random(7).shuffle(todo)
    todo = todo[:args.n]
    print(f"{len(done)} آگهی قبلاً برچسب خورده؛ {len(todo)} تا در این نوبت.")
    print(RUBRIC)

    labeled_now = 0
    for i, path in enumerate(todo, 1):
        text = path.read_text(encoding="utf-8")
        card = None
        if not args.no_card:
            try:
                card = make_card(path.name, text, args.model)
            except Exception as e:  # Ollama خاموش است یا JSON خراب برگشت
                print(
                    f"(کارت ساخته نشد: {type(e).__name__}) فقط متن نشان داده می‌شود.")
        show(path.name, text, card, i, len(todo))
        while True:
            ans = input(
                "\nبرچسب (2/1/0) | s=رد | f=متن کامل | q=خروج : ").strip().lower()
            if ans in ("0", "1", "2"):
                append_label(path.name, int(ans))
                labeled_now += 1
                break
            if ans == "s":
                break
            if ans == "f":
                print("\n" + text)
                continue
            if ans == "q":
                print(f"\nخروج. در این نوبت {labeled_now} برچسب ثبت شد.")
                return
            print("فقط یکی از: 0 1 2 s f q")
    print(f"\nتمام شد. در این نوبت {labeled_now} برچسب ثبت شد.")


if __name__ == "__main__":
    main()
