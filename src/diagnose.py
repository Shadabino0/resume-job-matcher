import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from evaluate import load_labels
from matcher import EMBED_MODEL, extract_skills, load_jobs, normalize
from ranking import job_skills

DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
LEVEL_WORDS = ["intern", "کارآموز", "junior",
               "جونیور", "senior", "سنیور", "lead"]


def level_hints(text: str):
    """سابقه‌ی خواسته‌شده و کلمات سطح را تقریبی از متن بیرون می‌کشد."""
    t = normalize(text).translate(DIGITS)
    years = re.findall(r"(\d+)\s*\+?\s*(?:years?|سال)(?!\w)", t)
    words = [w for w in LEVEL_WORDS if w in t]
    return years, words


def ranks(scores, names):
    order = sorted(range(len(names)), key=lambda i: -scores[i])
    return {names[i]: pos for pos, i in enumerate(order, 1)}


def main():
    labels = load_labels()
    resume = Path("data/resume.txt").read_text(encoding="utf-8")
    jobs = {n: t for n, t in load_jobs().items() if n in labels}
    names = list(jobs)
    mine = extract_skills(resume)

    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(
        [f"query: {resume}"] + [f"passage: {jobs[n]}" for n in names],
        normalize_embeddings=True,
    )
    sim = [float(x) for x in emb[1:] @ emb[0]]

    rule, hyb, changed = [], [], 0
    for n in names:
        rs, hs = extract_skills(jobs[n]), job_skills(n, jobs[n])
        rule.append(len(rs & mine) / len(rs) if rs else 0.0)
        hyb.append(len(hs & mine) / len(hs) if hs else 0.0)
        changed += rs != hs

    r_emb, r_rule, r_hyb = ranks(sim, names), ranks(
        rule, names), ranks(hyb, names)
    dist = {v: sum(labels[n] == v for n in names) for v in (0, 1, 2)}
    print("توزیع برچسب‌ها:", dist)
    print(f"LLM در {changed} از {len(names)} آگهی مهارت جدید اضافه کرد\n")
    print(f"{'job':<8}{'برچسب':<7}{'r_emb':<7}{'r_rule':<8}{'r_hyb':<7}{'مشترک':<8}سابقه / سطح")
    for n in sorted(names, key=lambda n: (-labels[n], r_emb[n])):
        js = job_skills(n, jobs[n])
        years, words = level_hints(jobs[n])
        ov = f"{len(js & mine)}/{len(js)}"
        print(
            f"{n[:-4]:<8}{labels[n]:<7}{r_emb[n]:<7}{r_rule[n]:<8}{r_hyb[n]:<7}{ov:<8}{years} {words}")


if __name__ == "__main__":
    main()
