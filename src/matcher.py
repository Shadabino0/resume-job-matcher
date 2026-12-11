import re
import sys
from pathlib import Path

from sentence_transformers import SentenceTransformer

EMBED_MODEL = "intfloat/multilingual-e5-small"

# لیست ساده‌ی مهارت‌ها (baseline قاعده‌محور؛ بعداً با LLM جایگزین و مقایسه می‌شود)
# هر مهارت: نام استاندارد -> همه‌ی اسم‌هایی که در آگهی‌ها می‌آید (انگلیسی و فارسی)
SKILL_ALIASES = {
    "python": ["python", "پایتون"],
    "pytorch": ["pytorch", "پایتورچ"],
    "tensorflow": ["tensorflow", "تنسورفلو"],
    "scikit-learn": ["scikit-learn", "sklearn", "سایکیت لرن"],
    "pandas": ["pandas", "پاندا"],
    "numpy": ["numpy", "نامپای"],
    "fastapi": ["fastapi"],
    "django": ["django", "جنگو"],
    "flask": ["flask", "فلسک"],
    "docker": ["docker", "داکر"],
    "kubernetes": ["kubernetes", "k8s", "کوبرنتیز"],
    "linux": ["linux", "لینوکس"],
    "git": ["git"],
    "sql": ["sql", "اس کیو ال"],
    "database": ["database", "دیتابیس", "پایگاه داده", "پایگاه داده ها"],
    "postgresql": ["postgresql", "postgres", "پستگرس"],
    "mongodb": ["mongodb", "mongo", "مونگو"],
    "redis": ["redis", "ردیس"],
    "machine learning": ["machine learning", "یادگیری ماشین"],
    "deep learning": ["deep learning", "یادگیری عمیق"],
    "nlp": ["nlp", "natural language processing", "پردازش زبان طبیعی"],
    "llm": ["llm", "llms", "large language model", "مدل زبانی بزرگ",
            "مدل های زبانی بزرگ", "مدل زبان بزرگ", "مدل های زبان بزرگ"],
    "rag": ["rag", "retrieval augmented generation", "retrieval-augmented generation"],
    "langchain": ["langchain"],
    "transformers": ["transformers", "transformer", "ترنسفورمر"],
    "hugging face": ["hugging face", "huggingface", "هاگینگ فیس"],
    "prompt engineering": ["prompt engineering", "مهندسی پرامپت", "پرامپت نویسی"],
    "aws": ["aws"], "langgraph": ["langgraph"],
    "llamaindex": ["llamaindex", "llama index"],
    "fine-tuning": ["fine-tuning", "fine tuning", "finetuning", "lora", "peft"],
    "mlops": ["mlops"],
    "statsmodels": ["statsmodels"],    "vllm": ["vllm"],
    "ollama": ["ollama"],
    "lstm": ["lstm"],
    "sarimax": ["sarimax"],
}


def normalize(text: str) -> str:
    """یکدست‌سازی متن: حروف کوچک، ی/ک عربی به فارسی، نیم‌فاصله به فاصله."""
    text = text.lower()
    return text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")


# برای هر مهارت یک regex می‌سازیم. (?<!\w) و (?!\w) یعنی کلمه‌ی کامل باشد
# (مثلاً sql داخل postgresql پیدا نشود). \w حروف فارسی را هم کلمه حساب می‌کند.
SKILL_PATTERNS = {
    name: re.compile(
        "|".join(rf"(?<!\w){re.escape(normalize(a))}(?!\w)" for a in aliases))
    for name, aliases in SKILL_ALIASES.items()
}


def extract_skills(text: str) -> set[str]:
    text = normalize(text)
    return {name for name, pattern in SKILL_PATTERNS.items() if pattern.search(text)}


def load_jobs(jobs_dir: str = "data/jobs") -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(Path(jobs_dir).glob("*.txt"))}


def rank_jobs(resume: str, jobs: dict[str, str]):
    model = SentenceTransformer(EMBED_MODEL)
    names = list(jobs)
    # مدل e5 برای هر دو طرف پیشوند "query: " (تقارن متنی) یا "passage: " می‌خواهد
    emb = model.encode(
        [f"query: {resume}"] + [f"passage: {jobs[n]}" for n in names],
        normalize_embeddings=True,
    )
    # بردارها نرمال‌اند، پس ضرب داخلی = cosine similarity
    scores = emb[1:] @ emb[0]
    resume_skills = extract_skills(resume)

    results = []
    for name, score in zip(names, scores):
        job_skills = extract_skills(jobs[name])
        results.append({
            "job": name,
            "score": float(score),
            "matched": sorted(job_skills & resume_skills),
            "missing": sorted(job_skills - resume_skills),
        })
    return sorted(results, key=lambda r: r["score"], reverse=True)


if __name__ == "__main__":
    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    ranked = rank_jobs(resume, load_jobs())
    for r in ranked:
        print(f"{r['score']:.3f}  {r['job']}")
        print(f"   دارم: {r['matched']}")
        print(f"   کم دارم: {r['missing']}")
