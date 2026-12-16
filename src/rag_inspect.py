
import json

from ask import norm

rows = [json.loads(l)
        for l in open("data/rag/gen_eval.jsonl", encoding="utf-8")]
chunks = {c["id"]: c for c in json.load(
    open("data/rag/chunks.json", encoding="utf-8"))}

print("=" * 30, "A) ادعاهای تأییدشده", "=" * 30)
n = 0
for r in rows:
    for c in r["claims"]:
        n += 1
        print(f"\n[{n}] سؤال: {r['q']}")
        print(f"    ادعا:     {c.get('text')}")
        print(f"    نقل‌قول:  «{c.get('quote')}»   ({c.get('chunk_id')})")
print(f"\nجمع: {n} ادعای تأییدشده. برای هر کدام بنویس: پشتیبانی می‌شود (بله/نه)")

print("\n" + "=" * 30, "B) ادعاهای ردشده", "=" * 30)
for r in rows:
    for c in r["rejected_claims"]:
        cid, quote = c.get("chunk_id"), str(c.get("quote", ""))
        chunk = chunks.get(cid)
        print(f"\nسؤال: {r['q']}")
        print(f"  ادعا:    {c.get('text')}")
        print(f"  نقل‌قول: «{quote}»   ({cid})")
        if chunk is None:
            print("  ← این شناسه‌ی تکه اصلاً در ایندکس نیست (مدل شناسه ساخته).")
            continue
        words, text = norm(quote).split(), norm(
            chunk["title"] + " " + chunk["text"])
        hit = sum(w in text for w in words)
        print(f"  {hit} از {len(words)} کلمه‌ی نقل‌قول در تکه هست"
              f"{' (احتمالاً بازنویسی/جابه‌جایی)' if hit >= 0.7 * max(len(words), 1) else ' (احتمالاً ساختگی/ترجمه)'}")
        print(f"  متن تکه: {chunk['text'][:350].replace(chr(10), ' | ')}")

print("\n" + "=" * 30, "C) سؤال‌های مثبت بدون جواب", "=" * 30)
for r in rows:
    if not r["negative"] and not r["answered"] and not r["error"]:
        print(f"\nسؤال: {r['q']}")
        print(f"  آگهی‌های درست: {r['expected']}")
        print(f"  خروجی خام مدل: {str(r['raw'])[:300]}")
