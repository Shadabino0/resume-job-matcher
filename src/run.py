"""
run.py — خط لوله‌ی نهایی: رزومه + همه‌ی آگهی‌ها -> گزارش رتبه‌بندی‌شده

اجرا (از ریشه‌ی پروژه):
    python src/run.py                 # با خلاصه‌ی Ollama
    python src/run.py --no-llm        # بدون Ollama (سریع)
    python src/run.py --tier1 10 --tier2 12

مراحل:
    ۱) embedding (e5) و BM25 روی همه‌ی آگهی‌ها   ← همان روش‌های ارزیابی‌شده در evaluate_v2.py
    ۲) ترکیب با RRF  ->  سطح ۱ و سطح ۲
    ۳) برای هر آگهی: Ollama «فقط آگهی» را می‌خواند و مهارت‌های الزامی/ترجیحی، سابقه و مدرک را درمی‌آورد
    ۴) مقایسه با رزومه با کد معمولی (جستجوی متنی)، نه با LLM  ← هر ادعا قابل بررسی است
    ۵) نوشتن reports/matches_<تاریخ>.md
"""
import argparse
import json
import re
from datetime import date
from pathlib import Path

from clean import strip_boilerplate
from evaluate_v2 import fuse_rrf, score_bm25, score_embedding, to_ranks
from matcher import extract_skills, load_jobs

META_FILE = Path("data/jobs_meta.json")
EXPL_DIR = Path("data/explanations")
REPORT_DIR = Path("reports")
DEFAULT_MODEL = "qwen2.5:3b"

PROMPT = """Read this job posting and return ONLY a JSON object:
{{
 "required_skills": ["tools/technologies/skills the posting explicitly REQUIRES (max 10)"],
 "preferred_skills": ["skills the posting lists only as optional / an advantage (max 8)"],
 "min_years": "years of experience required (e.g. '2 years'), or 'unknown'",
 "degree": "degree level required (e.g. 'Master or PhD'), or 'unknown'",
 "summary": "one sentence: what will the person do in this job"
}}
Rules: use ONLY what is written in the posting. Keep each skill name short (e.g. "PyTorch", "Docker")
in the language it is written. Never invent anything; if unsure, leave it out or write 'unknown'.

JOB POSTING:
{job}
"""


def extract_job_info(name, job_text, model):
    """Ollama فقط آگهی را می‌خواند. نتیجه فقط به اسم آگهی کش می‌شود."""
    cache = EXPL_DIR / f"{name}.job.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    from openai import OpenAI  # همان کلاینتی که llm_extract.py استفاده می‌کند
    client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": PROMPT.format(job=job_text[:5000])}],
        response_format={"type": "json_object"},
        temperature=0,
    )
    data = json.loads(resp.choices[0].message.content)
    EXPL_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def split_by_resume(skills, resume):
    """مهارت‌های آگهی را با رزومه مقایسه می‌کند (بدون LLM).
    اول مهارت را با جدول SKILL_ALIASES پروژه به نام استاندارد برمی‌گرداند (مثلاً «یادگیری ماشین» =
    Machine Learning)؛ اگر در جدول نبود، فقط جستجوی متنی ساده در رزومه می‌کند."""
    mine = extract_skills(resume)
    low = resume.lower()
    have, miss, seen = [], [], set()
    for s in skills if isinstance(skills, list) else []:
        if not isinstance(s, str) or not s.strip() or s.strip().lower() in seen:
            continue
        s = s.strip()
        seen.add(s.lower())
        canon = extract_skills(s)
        if canon:
            found = bool(canon & mine)
        else:
            found = bool(re.search(r"(?<!\w)" + re.escape(s.lower()) + r"(?!\w)", low))
        (have if found else miss).append(s)
    return have, miss


def hard_facts(text):
    """شرایط ثابت آگهی با regex (نه LLM): سابقه، سربازی، جنسیت. (فیلد «نوع همکاری» سایت گاهی مزایا را دارد، پس حذف شد.)"""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    facts, seen, skip = [], set(), set()

    def add(x):
        if x not in seen:
            seen.add(x)
            facts.append(x)

    for i, l in enumerate(lines):
        if i in skip:
            continue
        if re.search(r"[\d۰-۹]+\s*سال\s+سابقه", l) and len(l) < 90:
            add(l)
        elif re.search(r"امریه|سربازی|پایان خدمت|معافیت|ترجیحاً\s*(آقا|خانم)|فقط\s*(آقا|خانم)|آقایان|خانم‌ها", l) and len(l) < 90:
            add(l)
    return facts


def title_of(name, text, meta):
    t = (meta.get(name) or {}).get("title")
    if t:
        return t
    for line in text.splitlines():
        if line.strip():
            return line.strip()[:90]
    return name


def fmt_list(items, cap=10):
    if not items:
        return "—"
    extra = f" (+{len(items) - cap} مورد دیگر)" if len(items) > cap else ""
    return "، ".join(items[:cap]) + extra


def render_job(i, name, text, meta, rank_emb, rank_bm, info, resume, err):
    m = meta.get(name) or {}
    url = m.get("url") or m.get("link")
    lines = [f"### {i}. {title_of(name, text, meta)}",
             f"- فایل: `{name}`  |  رتبه در embedding: {rank_emb:.0f}  |  رتبه در BM25: {rank_bm:.0f}"]
    if url:
        lines.append(f"- لینک: {url}")
    facts = hard_facts(text)
    if facts:
        lines.append("- **شرایط ثابت (از متن، بدون LLM):** " + " | ".join(facts[:4]))
    if info:
        req_have, req_miss = split_by_resume(info.get("required_skills"), resume)
        _, pref_miss = split_by_resume(info.get("preferred_skills"), resume)
        if info.get("summary"):
            lines.append(f"- **خلاصه‌ی شغل (مدل):** {info['summary']}")
        lines += [f"- **مدرک موردنیاز (تخمین مدل؛ سابقه را از «شرایط ثابت» بخوان):** {info.get('degree', 'unknown')}",
                  f"- **مهارت‌های الزامی که در رزومه‌ات پیدا شد:** {fmt_list(req_have)}",
                  f"- **مهارت‌های الزامی که در رزومه‌ات پیدا نشد:** {fmt_list(req_miss)}",
                  f"- **مهارت‌های ترجیحی که پیدا نشد:** {fmt_list(pref_miss)}"]
    elif err:
        lines.append(f"- (خلاصه ساخته نشد: {err})")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier1", type=int, default=10)
    ap.add_argument("--tier2", type=int, default=12)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-llm", action="store_true")
    args = ap.parse_args()

    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    jobs = strip_boilerplate(load_jobs())
    meta = json.loads(META_FILE.read_text(encoding="utf-8")) if META_FILE.exists() else {}
    print(f"رزومه + {len(jobs)} آگهی")

    # ── ۱ و ۲: امتیازدهی، ترکیب، سطح‌بندی ──
    emb = score_embedding(resume, jobs, jobs)
    bm = score_bm25(resume, jobs, jobs)
    fused = fuse_rrf(emb, bm)
    r_emb, r_bm = to_ranks(emb), to_ranks(bm)
    order = sorted(fused, key=lambda n: -fused[n])
    tier1 = order[:args.tier1]
    tier2 = order[args.tier1:args.tier1 + args.tier2]

    # ── ۳ تا ۵: استخراج از آگهی، مقایسه با رزومه، گزارش ──
    out = [f"# نتایج تطبیق رزومه — {date.today()}",
           f"تعداد آگهی‌های بررسی‌شده: {len(jobs)}  |  روش: embedding(e5) + BM25 با ترکیب RRF\n",
           "> رتبه‌بندی با embedding و BM25 انجام شده. «خلاصه‌ی شغل»، «مدرک» و فهرست مهارت‌های آگهی را یک مدل کوچک "
           "محلی از متن آگهی درآورده و ممکن است اشتباه باشد. «پیدا شد/پیدا نشد» با جدول مهارت‌های پروژه و جستجوی متنی در رزومه انجام شده؛ مهارت‌های خارج از جدول را فقط با "
           "عین همان واژه پیدا می‌کند. قبل از اپلای، خود آگهی را بخوان.\n"]
    llm_ok = not args.no_llm
    for title, group, start in [("بسیار مناسب", tier1, 1), ("مرتبط ولی نه کاملاً مطابق", tier2, args.tier1 + 1)]:
        out.append(f"## {title}\n")
        for i, name in enumerate(group, start):
            info = err = None
            if llm_ok:
                try:
                    info = extract_job_info(name, jobs[name], args.model)
                except Exception as e:           # Ollama خاموش یا خروجی خراب
                    err = type(e).__name__
                    if "Connection" in err or isinstance(e, (ConnectionError, OSError)):
                        llm_ok = False           # برای بقیه تلاش نکن
                        print("Ollama در دسترس نیست؛ بقیه بدون خلاصه می‌آیند.")
            out.append(render_job(i, name, jobs[name], meta, r_emb[name], r_bm[name], info, resume, err))
            print(f"  {i:>2}. {title_of(name, jobs[name], meta)[:70]}")

    REPORT_DIR.mkdir(exist_ok=True)
    path = REPORT_DIR / f"matches_{date.today()}.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(f"\nگزارش: {path}")


if __name__ == "__main__":
    main()
