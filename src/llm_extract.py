from typing import Literal

from openai import OpenAI
from pydantic import BaseModel, ValidationError
import sys

from matcher import extract_skills, load_jobs

# Ollama مثل یک API شبیه OpenAI روی کامپیوتر خودت اجرا می‌شود
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5:3b"

# ۱) قالبی که از LLM می‌خواهیم. pydantic چک می‌کند خروجی دقیقاً همین شکل را دارد.


class JobInfo(BaseModel):
    title: str
    level: Literal["intern", "junior", "mid", "senior", "unknown"]
    must_have: list[str]
    nice_to_have: list[str]


# ۲) دستور به مدل
SYSTEM = """You extract data from job postings (Persian or English).
Read the ENTIRE posting (requirements, responsibilities and nice-to-have sections), not only the summary block at the top.
Return ONLY a JSON object with these keys:
- "title": string
- "level": one of "intern", "junior", "mid", "senior", "unknown"
- "must_have": every technology or skill that is required, anywhere in the posting
- "nice_to_have": only skills the posting lists as a bonus / advantage / nice to have
Rules:
- Use short lowercase English names like "fastapi", "rag", "langchain", never sentences.
- A skill goes in only ONE of the two lists.
- Ignore tools the posting says are NOT sufficient or NOT required.
- Include only skills explicitly mentioned. Never invent skills."""

# ۳) فراخوانی مدل، با چند بار تلاش مجدد اگر خروجی خراب بود


def extract(text: str, retries: int = 3) -> JobInfo:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    for attempt in range(retries):
        resp = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        try:
            return JobInfo.model_validate_json(raw)
        except ValidationError as e:
            print(f"  تلاش {attempt + 1}: خروجی نامعتبر، دوباره می‌پرسم")
            # خطا را به مدل نشان می‌دهیم تا خودش را اصلاح کند
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {"role": "user", "content": f"Invalid output: {e}\nReturn ONLY valid JSON."})
    raise RuntimeError("مدل بعد از چند تلاش JSON معتبر نداد")


# ۴) اجرا روی چند آگهی و مقایسه با روش قاعده‌محور
if __name__ == "__main__":
    for name, text in list(load_jobs().items())[:3]:
        print(f"\n{name}")
        info = extract(text)
        print("  سطح     :", info.level)
        print("  ضروری   :", info.must_have)
        print("  امتیازی :", info.nice_to_have)
        print("  قواعد   :", sorted(extract_skills(text)))
