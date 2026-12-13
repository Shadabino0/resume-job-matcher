"""
clean.py — حذف قالب ثابت سایت (منو، فوتر، ویجت‌ها) از متن آگهی‌ها.

ایده: هر خطی که عیناً در بیش از ۲۵٪ آگهی‌ها تکرار شده، بخشی از قالب سایت است
و اطلاعاتی درباره‌ی خود آگهی ندارد. این قانون عمومی است و به برچسب‌ها نگاه نمی‌کند،
پس خطر overfit شدن به داده‌ی ارزیابی ندارد.
"""
import re
from collections import Counter


def _lines(text: str) -> list[str]:
    return [l.strip() for l in text.splitlines() if l.strip()]


# عنوان آگهی‌های «مشابه» که صفحه‌ی سایت پایین هر آگهی نشان می‌دهد؛ شکلشان «عنوان - آقا/خانم» است
CARD_LINE = re.compile(r"\s-\s*(آقا|خانم)\s*$")


def find_boilerplate(jobs: dict[str, str], min_frac: float = 0.25) -> set[str]:
    df = Counter()
    for t in jobs.values():
        df.update(set(_lines(t)))
    cutoff = min_frac * len(jobs)
    return {line for line, c in df.items() if c > cutoff}


def strip_boilerplate(jobs: dict[str, str], min_frac: float = 0.25,
                      verbose: bool = True) -> dict[str, str]:
    # گام ۱: حذف کارت‌های «آگهی مشابه» (به آمار ربطی ندارد)
    cards = 0
    stripped = {}
    for name, text in jobs.items():
        ls = _lines(text)
        kept = [l for l in ls if not CARD_LINE.search(l)]
        cards += len(ls) - len(kept)
        stripped[name] = "\n".join(kept) if kept else text
    jobs_orig, jobs = jobs, stripped
    if verbose and cards:
        print(f"کارت «آگهی مشابه»: {cards} خط حذف شد")
    if len(jobs) < 20:                       # برای مجموعه‌ی خیلی کوچک آماری معنا ندارد
        return jobs
    common = find_boilerplate(jobs, min_frac)
    out = {}
    for name, text in jobs.items():
        kept = [l for l in _lines(text) if l not in common]
        out[name] = "\n".join(kept) if kept else text   # اگر چیزی نماند، متن اصلی را نگه دار
    if verbose:
        before = sum(len(t) for t in jobs_orig.values()) // len(jobs_orig)
        after = sum(len(t) for t in out.values()) // len(out)
        print(f"قالب سایت: {len(common)} خط تکراری حذف شد | "
              f"طول میانگین هر آگهی: {before} -> {after} کاراکتر")
    return out