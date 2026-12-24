"""Passage search: a local Qdrant collection with a dense and a key-word vector per passage."""

import atexit
import re
from collections import Counter
from dataclasses import asdict, dataclass
from functools import lru_cache
from zlib import crc32

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client import models as q

from defence_research import config, sources
from defence_research.sources import Passage

EMBEDDER = ("Xenova/bge-small-en-v1.5", "ea104dacec62c0de699686887e3f920caeb4f3e3")
GRADER = ("Xenova/ms-marco-MiniLM-L-6-v2", "a09144355adeed5f58c8ed011d209bf8ee5a1fec")
FILES = ("tokenizer.json", "onnx/model_int8.onnx")
CANDIDATES = 10  # passages that the grader reads per search
COLLECTION = "passages"
STOPWORDS = frozenset(
    "a an and are as at be been by did do does for from had has have how in is it its of on or our"
    " that the their these this to was we were what when which who will with".split()
)


@dataclass
class Hit:
    passage: Passage
    score: float
    grade: float = 0.0  # how well the passage answers the query, see grade()


class Onnx:
    """An 8-bit model on the CPU. One text at a time: in a batch, the numbers of an int8 model
    depend on the neighbours."""

    def __init__(self, repo: str, revision: str) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        folder = config.MODELS_DIR / repo.split("/")[1]
        for name in FILES:
            if not (folder / name).exists():
                hf_hub_download(repo, name, revision=revision, local_dir=folder)
        self.tokenizer = Tokenizer.from_file(str(folder / FILES[0]))
        self.tokenizer.enable_truncation(512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(folder / FILES[1]), options, providers=["CPUExecutionProvider"]
        )

    def run(self, *texts: str) -> np.ndarray:
        tokens = self.tokenizer.encode(*texts)
        feed = {
            "input_ids": tokens.ids,
            "attention_mask": tokens.attention_mask,
            "token_type_ids": tokens.type_ids,
        }
        feed = {name: np.array([ids], dtype=np.int64) for name, ids in feed.items()}
        return self.session.run(None, feed)[0][0]


class Embedder(Onnx):
    def encode(self, text: str, query: bool = False) -> np.ndarray:
        if query:
            text = f"Represent this sentence for searching relevant passages: {text}"
        first = self.run(text)[0]
        return first / np.linalg.norm(first)


@lru_cache(maxsize=1)
def embedder() -> Embedder:
    return Embedder(*EMBEDDER)


@lru_cache(maxsize=1)
def grader() -> Onnx:
    return Onnx(*GRADER)


def grade(query: str, topic: str, hits: list[Hit]) -> list[Hit]:
    """Best first. The grader reads the query and a passage together; its score is a logit.

    The query alone is not enough: "What did Lisbon say about ISIL?" fits every passage of the
    Lisbon declaration. So the topic ("ISIL") is graded as well, and the mean of the two counts.
    """
    for hit in hits:
        text = f"{hit.passage.title} ({hit.passage.date[:4]}): {hit.passage.text}"
        grades = [float(grader().run(q, text)[0]) for q in (query, topic or query)]
        hit.grade = sum(grades) / 2
    return sorted(hits, key=lambda h: -h.grade)


def keywords(text: str) -> q.SparseVector:
    """Word counts, saturated as in BM25. Qdrant weights them by inverse document frequency."""
    words = [w for w in re.findall(r"\w+", text.casefold()) if w not in STOPWORDS]
    counts = Counter(crc32(w[:12].encode()) for w in words)
    return q.SparseVector(
        indices=list(counts), values=[c * 2.2 / (c + 1.2) for c in counts.values()]
    )


class Store:
    def __init__(self, passages: list[Passage] | None = None, path=None) -> None:
        """Opens the collection at `path`, or builds one from `passages` (in memory if no path)."""
        self.client = QdrantClient(path=str(path)) if path else QdrantClient(":memory:")
        if passages is not None:
            self._build(passages)

    def _build(self, passages: list[Passage]) -> None:
        if self.client.collection_exists(COLLECTION):
            self.client.delete_collection(COLLECTION)
        self.client.create_collection(
            COLLECTION,
            vectors_config={"dense": q.VectorParams(size=384, distance=q.Distance.COSINE)},
            sparse_vectors_config={"words": q.SparseVectorParams(modifier=q.Modifier.IDF)},
        )
        points = []
        for number, p in enumerate(passages):
            text = f"{p.title} ({p.date[:4]}), {p.ref}: {p.text}"
            vectors = {"dense": embedder().encode(text).tolist(), "words": keywords(text)}
            points.append(q.PointStruct(id=number, vector=vectors, payload=asdict(p)))
        for start in range(0, len(points), 200):
            self.client.upsert(COLLECTION, points[start : start + 200])

    def whole(self, document: str, ref: str) -> list[Passage]:
        """All parts of one article or paragraph, in reading order."""
        must = [
            q.FieldCondition(key="document", match=q.MatchValue(value=document)),
            q.FieldCondition(key="ref", match=q.MatchValue(value=ref)),
        ]
        points, _ = self.client.scroll(COLLECTION, q.Filter(must=must), limit=20)
        return sorted((Passage(**p.payload) for p in points), key=lambda p: p.id)

    def search(
        self, query: str, document: list[str] | None = None, k: int = 5, mode: str = "hybrid"
    ) -> list[Hit]:
        """document: only passages of these documents. mode: hybrid, dense or words."""
        only = None
        if document:
            only = q.Filter(must=[q.FieldCondition(key="document", match=q.MatchAny(any=document))])
        dense = {"query": embedder().encode(query, query=True).tolist(), "using": "dense"}
        words = {"query": keywords(query), "using": "words"}
        if mode == "hybrid":
            ask = {
                "prefetch": [q.Prefetch(**v, filter=only, limit=20) for v in (dense, words)],
                "query": q.FusionQuery(fusion=q.Fusion.RRF),
            }
        else:
            ask = dense if mode == "dense" else words
        result = self.client.query_points(COLLECTION, **ask, query_filter=only, limit=k)
        return [Hit(Passage(**p.payload), p.score) for p in result.points]


def build() -> int:
    items = sources.load_passages()
    store = Store(items, config.DATA / "index")
    store.client.close()
    return len(items)


def open_store(path) -> Store:
    opened = Store(path=path)
    atexit.register(opened.client.close)
    return opened


@lru_cache(maxsize=1)
def store() -> Store:
    return open_store(config.DATA / "index")
