from pathlib import Path

from llm_extract import extract

text = Path("data/section_test.txt").read_text(encoding="utf-8")
info = extract(text)
print("ضروری:", info.must_have)
