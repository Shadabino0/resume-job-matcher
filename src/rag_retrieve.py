"""
rag_retrieve.py — بازیابی تکه‌ها برای یک سؤال (بدون LLM)

همان روش ارزیابی‌شده‌ی پروژه: e5 + BM25 + RRF، ولی این بار روی تکه‌ها.

اجرا (بعد از python src/rag_index.py):
    python src/rag_retrieve.py "کدام آگهی‌ها Kafka می‌خواهند؟"
    python src/rag_retrieve.py "وظایف این شغل چیست؟" --job job_08.txt --k 4

اول بازیابی را جدا بررسی می‌کنیم؛ اگر تکه‌ی درست بالا نیاید، هیچ LLM‌ای جواب درست نمی‌دهد.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from evaluate_v2 import fuse_rrf
from matcher import EMBED_MODEL

RAG_DIR = Path("data/rag")


def tok(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


# کلمات «سؤالی» که در متن آگهی‌ها معنایی ندارند و فقط BM25 را با تطبیق‌های تصادفی گمراه می‌کنند
STOP = set("""
کدام کدامیک کدامند آگهی ها های می میخواهند خواهند خواهد خواهم چه چیست چیه چی چند چقدر آیا است هست هستند
نیست و در از را به با که این آن برای یا هم تا بر شده شود شغل موقعیت
which what the a an is are do does job jobs posting postings require requires required need needs want wants
for of in to and or with have has
""".split())


def query_tokens(query: str) -> list[str]:
    """توکن‌های سؤال برای BM25 بدون کلمه‌های سؤالی. اگر چیزی نماند، همان توکن‌های کامل."""
    kept = [w for w in tok(query) if w not in STOP]
    return kept or tok(query)


class Index:
    def __init__(self, rag_dir: Path = RAG_DIR):
        self.chunks = json.loads(
            (rag_dir / "chunks.json").read_text(encoding="utf-8"))
        self.emb = np.load(rag_dir / "embeddings.npy")
        self.by_id = {c["id"]: c for c in self.chunks}
        self.bm25 = BM25Okapi(
            [tok(f"{c['title']} {c['text']}") for c in self.chunks])
        self._model = None

    def _embed_query(self, query: str):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(EMBED_MODEL)
        return self._model.encode([f"query: {query}"], normalize_embeddings=True)[0]

    def retrieve(self, query: str, k: int = 6, job: str | None = None,
                 max_per_job: int | None = 2, drop_stopwords: bool = True) -> list[dict]:
        """max_per_job: حداکثر تعداد تکه از یک آگهی (تنوع). وقتی job مشخص است نادیده گرفته می‌شود.
        drop_stopwords: کلمه‌های سؤالی را از ورودی BM25 حذف می‌کند."""
        ids = [c["id"] for c in self.chunks]
        keep = [i for i, c in enumerate(
            self.chunks) if job is None or c["job"] == job]
        if not keep:
            return []
        dense = self.emb @ self._embed_query(query)
        sparse = self.bm25.get_scores(query_tokens(
            query) if drop_stopwords else tok(query))
        s_dense = {ids[i]: float(dense[i]) for i in keep}
        s_sparse = {ids[i]: float(sparse[i]) for i in keep}
        fused = fuse_rrf(s_dense, s_sparse)
        ranked = sorted(fused, key=lambda x: -fused[x])
        if max_per_job and job is None:          # جلوگیری از اینکه یک آگهی همه‌ی جاها را بگیرد
            top, per_job = [], Counter()
            for cid in ranked:
                j = self.by_id[cid]["job"]
                if per_job[j] < max_per_job:
                    top.append(cid)
                    per_job[j] += 1
                if len(top) == k:
                    break
        else:
            top = ranked[:k]
        return [{**self.by_id[i], "score": fused[i], "dense": s_dense[i], "bm25": s_sparse[i]} for i in top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--job", default=None,
                    help="فقط در همین آگهی جستجو کن، مثلاً job_08.txt")
    ap.add_argument("--max-per-job", type=int, default=2,
                    help="حداکثر تکه از هر آگهی؛ ۰ = بدون محدودیت")
    ap.add_argument("--keep-stopwords", action="store_true",
                    help="کلمه‌های سؤالی را از BM25 حذف نکن")
    args = ap.parse_args()

    for r in Index().retrieve(args.query, k=args.k, job=args.job, max_per_job=args.max_per_job,
                              drop_stopwords=not args.keep_stopwords):
        print(
            f"\n[{r['id']}] {r['title']}   (dense={r['dense']:.3f}  bm25={r['bm25']:.1f})")
        print("   " + r["text"][:300].replace("\n", " | "))


if __name__ == "__main__":
    main()
