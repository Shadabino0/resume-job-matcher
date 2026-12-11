from pydantic import BaseModel, ValidationError

from llm_extract import MODEL, client
from matcher import extract_skills, load_jobs, normalize
import re


class SkillList(BaseModel):
    skills: list[str]


# عمداً هیچ مثال واقعی در پرامپت نیست تا مدل آن را تکرار نکند
PROMPT = """List the technical skills, tools, frameworks and technologies mentioned in this job-posting excerpt (Persian or English).
Return ONLY JSON in this shape: {"skills": ["<name>", "<name>"]}
Rules: each item is a SHORT name (1-3 words, lowercase English), never a sentence.
Only things explicitly written in the text. No soft skills."""

BAD_WORDS = ("experience", "skills", "ability", "understanding", "knowledge",
             "years", "communication", "ownership")
GENERIC = {"ai", "api", "make", "token", "schedule", "credentials", "production",
           "evaluation", "english", "persian", "error handling"}


def split_chunks(text: str, max_chars: int = 1200) -> list[str]:
    """آگهی را به تکه‌های کوچک (حداکثر ۱۲۰۰ کاراکتر) می‌برد، با مرز خط."""
    chunks, cur = [], ""
    for line in text.splitlines():
        if len(cur) + len(line) > max_chars and cur:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    return chunks


def llm_skills(chunk: str, retries: int = 2) -> list[str]:
    messages = [{"role": "system", "content": PROMPT},
                {"role": "user", "content": chunk}]
    for _ in range(retries):
        raw = client.chat.completions.create(
            model=MODEL, messages=messages, temperature=0,
            response_format={"type": "json_object"},
        ).choices[0].message.content
        try:
            return SkillList.model_validate_json(raw).skills
        except ValidationError as e:
            messages += [{"role": "assistant", "content": raw},
                         {"role": "user", "content": f"Invalid: {e}\nReturn ONLY valid JSON."}]
    return []


def clean(items: list[str], text: str, text_skills: set[str]) -> set[str]:
    """خروجی خام مدل را به اسم‌های استاندارد تبدیل و مهارت‌های ساختگی را حذف می‌کند."""
    norm_text = normalize(text)
    out = set()
    for item in items:
        # ۱) مهارت شناخته‌شده: فقط اگر واقعاً در متن آگهی هست (جلوی hallucination)
        out |= extract_skills(item) & text_skills
        # ۲) مهارت ناشناخته: کوتاه باشد، جمله نباشد و عیناً در متن آگهی بیاید
        name = normalize(item).strip()
        in_text = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", norm_text)
        if (name not in GENERIC and len(name.split()) <= 3 and in_text
                and not any(b in name for b in BAD_WORDS)):
            out.add(name)

    return out


def extract_all(text: str) -> set[str]:
    """ترکیب روش قاعده‌محور و LLM (روی تکه‌های کوچک)."""
    text_skills = extract_skills(text)
    found = set()
    for chunk in split_chunks(text):
        found |= clean(llm_skills(chunk), text, text_skills)
    return text_skills | found


if __name__ == "__main__":
    for name, text in list(load_jobs().items())[:3]:
        rules = extract_skills(text)
        both = extract_all(text)
        print(f"\n{name}")
        print("  فقط قواعد   :", sorted(rules))
        print("  اضافه‌ی LLM :", sorted(both - rules))
