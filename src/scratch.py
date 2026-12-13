import json
from pathlib import Path

from clean import strip_boilerplate
from matcher import extract_skills, load_jobs

resume = Path("data/resume.txt").read_text(encoding="utf-8")
jobs = strip_boilerplate(load_jobs(), verbose=False)
# بعد از این یکی، job_125.txt و job_139.txt رو امتحان کن
name = "job_08.txt"

expl = next(Path("data/explanations").glob(f"{name}.*.json"))
print("مهارت‌های رزومه:", sorted(extract_skills(resume)))
print("\n--- توضیح Ollama ---")
print(json.dumps(json.loads(expl.read_text(encoding="utf-8")),
      ensure_ascii=False, indent=1))
print("\n--- متن آگهی (تمیزشده) ---")
print(jobs[name][:2500])
