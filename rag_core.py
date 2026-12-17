"""Contract-RAG core (capstone library). Parsing, clause-aware chunks, stemmed BM25,
optional mpnet, RRF fusion, GC/PC precedence linking. Built up through M9 D05-D07."""
import re
import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer
from sklearn.feature_extraction.text import CountVectorizer

CLAUSE = re.compile(r"^(\d+\.\d+)\s+(.+)$")
PART = {"GENERAL CONDITIONS": "GC", "PARTICULAR CONDITIONS": "PC"}

def parse_clauses(text):
    """-> {'GC 11.1': {'title':..., 'body':...}} in document order."""
    clauses, part, cid = {}, "GC", None
    for line in filter(None, map(str.strip, text.splitlines())):
        if line in PART:
            part = PART[line]; continue
        m = CLAUSE.match(line)
        if m:
            cid = f"{part} {m[1]}"; clauses[cid] = {"title": m[2], "body": ""}
        else:
            clauses[cid]["body"] += " " + line
    return clauses

def clause_chunks(clauses, max_words=250):
    """One chunk per clause; long clauses split with the header repeated."""
    rows = []
    for cid, c in clauses.items():
        body = c["body"].split()
        for s in range(0, len(body), max_words):
            rows.append((cid, f"[{cid} {c['title']}] {' '.join(body[s:s + max_words])}"))
    return pd.DataFrame(rows, columns=["clause", "text"])

_an, _st = CountVectorizer(stop_words="english").build_analyzer(), SnowballStemmer("english").stem
def bm25(docs, queries, k1=1.5, b=0.75):
    cv = CountVectorizer(analyzer=lambda s: [_st(w) for w in _an(s)])
    tf = cv.fit_transform(docs).toarray().astype(float)
    dl, n_t = tf.sum(1, keepdims=True), (tf > 0).sum(0)
    idf = np.log((len(docs) - n_t + 0.5) / (n_t + 0.5) + 1)
    W = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / dl.mean()))
    return (cv.transform(queries).toarray() > 0) @ W.T

def _rank(S):
    return (-S).argsort(1).argsort(1) + 1

class Retriever:
    def __init__(self, chunks, use_dense=True):
        self.chunks, self.model = chunks, None
        if use_dense:
            try:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer("all-mpnet-base-v2")
                self.E = self.model.encode(list(chunks.text), normalize_embeddings=True)
            except ImportError:
                pass
        self.name = "BM25-stemmed" + (" + mpnet (RRF)" if self.model else " only")

    def search(self, queries, k=3, link=True):
        S = bm25(self.chunks.text, queries)
        fused = np.where(S > 0, 1 / (60 + _rank(S)), 0)
        if self.model is not None:
            Q = self.model.encode(list(queries), normalize_embeddings=True)
            fused = fused + 1 / (60 + _rank(Q @ self.E.T))
        top = (-fused).argsort(1)[:, :k]
        # D04 lesson, again: zero-score ties fall back to INDEX order -> fake hits.
        # No evidence -> return nothing. The app must be able to say "no clause found".
        top = [t[fused[i, t] > 0] for i, t in enumerate(top)]
        return [self._link(t) if len(t) else t for t in top] if link else top

    def _link(self, idx):
        """GC x.y <-> PC x.y by clause number: a known relationship is encoded, not retrieved."""
        num = self.chunks.clause.str.split().str[1].to_numpy()
        return np.flatnonzero(np.isin(num, num[idx]))
