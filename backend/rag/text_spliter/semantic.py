import re
from bisect import bisect_left, bisect_right

import numpy as np
from langchain_core.documents import Document

from rag.core.embedding_provider import get_embeddings


def _sentence_vectors(sentences, encoder):
    model = encoder if encoder is not None else get_embeddings()
    for start in range(0, len(sentences), 32):
        batch = sentences[start : start + 32]
        vectors = np.asarray(model.encode_documents(batch)["dense"], dtype=np.float32)
        yield from vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


class SemanticSplitter:
    """同一页只编码一次，父子块共用原文坐标下的句间余弦距离。"""

    def __init__(self, text, child_size, overlap, *, encoder=None):
        self.overlap = overlap
        self.positions = []
        self.distances = {}
        if len(text) <= child_size:
            return
        sentences = []
        start = 0
        for match in re.finditer(r'(?:[。！？!?；;]+|\.(?=\s)|\n+)[”’」』"）)]*\s*', text):
            if text[start : match.end()].strip():
                sentences.append(text[start : match.end()].strip())
                self.positions.append(match.end())
            start = match.end()
        if text[start:].strip():
            sentences.append(text[start:].strip())
        elif self.positions:
            self.positions.pop()
        if self.positions:
            vectors = _sentence_vectors(sentences, encoder)
            previous = next(vectors)
            for position, current in zip(self.positions, vectors, strict=True):
                self.distances[position] = 1 - float(previous @ current)
                previous = current

    def split(self, doc, size, base=0):
        text = doc.page_content
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                # 在后半段优先断开语义变化最大的位置，长句没有候选点时按上限截断。
                first = base + start + max(size // 2, self.overlap + 1)
                lo = bisect_left(self.positions, first)
                hi = bisect_right(self.positions, base + end)
                if lo < hi:
                    end = max(self.positions[lo:hi], key=lambda p: (self.distances[p], p)) - base
            part = text[start:end]
            if part.strip():
                offset = start + len(part) - len(part.lstrip())
                yield Document(page_content=part.strip(), metadata={**doc.metadata, "start_index": offset})
            if end == len(text):
                break
            start = end - self.overlap
