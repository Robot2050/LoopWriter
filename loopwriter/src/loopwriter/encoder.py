"""
共享文本编码器 phi（论文 Section 3.3 用 BGE-M3）。

- BGEM3Encoder: 加载本地 BGE-M3（sentence-transformers 格式），输出归一化
  dense embedding，支持矩阵化批量相似度（供两层检索的 embedding 缓存使用）。
- NgramEncoder: 无外部依赖的字符 n-gram TF 余弦编码器，作为兜底后端。

两个后端都暴露：
    embed(texts) -> np.ndarray [n, d]（仅 dense 后端支持）
    similarity(text_a, text_b) -> float
通过 supports_dense 区分。
"""
import math
import re
from collections import Counter
from typing import List, Optional

import numpy as np


class BGEM3Encoder:
    """本地 BGE-M3 dense 检索编码器（惰性加载，线程安全）。"""

    supports_dense = True

    def __init__(self, model_path: str, device: Optional[str] = None,
                 batch_size: int = 16, max_length: int = 512):
        self.model_path = model_path
        self.device = device or "cpu"
        self.batch_size = batch_size
        self.max_length = max_length
        self._model = None
        self._lock = None

    def _ensure_model(self):
        if self._model is not None:
            return
        import threading
        if self._lock is None:
            self._lock = threading.Lock()
        with self._lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_path, device=self.device)
            self._model.max_seq_length = self.max_length

    def embed(self, texts: List[str]) -> np.ndarray:
        """返回 L2 归一化 embedding，shape [n, d]；余弦相似度 = 点积。"""
        self._ensure_model()
        vecs = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def similarity(self, text_a: str, text_b: str) -> float:
        vecs = self.embed([text_a, text_b])
        return float(np.dot(vecs[0], vecs[1]))


class NgramEncoder:
    """
    无外部依赖的兜底编码器：字符 n-gram 词频向量 + 余弦相似度。
    对中英文都有效；不支持 dense embed（supports_dense = False）。
    """

    supports_dense = False

    def __init__(self, n_min: int = 2, n_max: int = 4):
        self.n_min = n_min
        self.n_max = n_max

    def _tokenize(self, text: str) -> List[str]:
        text = (text or "").lower()
        words = re.findall(r"[a-z0-9]+", text)
        chars = re.sub(r"[a-z0-9\s]", " ", text)
        chars = re.sub(r"\s+", "", chars)
        tokens = list(words)
        for n in range(self.n_min, self.n_max + 1):
            tokens.extend(chars[i:i + n] for i in range(max(0, len(chars) - n + 1)))
        return tokens

    def encode(self, text: str) -> Counter:
        return Counter(self._tokenize(text))

    def similarity(self, text_a: str, text_b: str) -> float:
        va, vb = self.encode(text_a), self.encode(text_b)
        if not va or not vb:
            return 0.0
        common = set(va) & set(vb)
        dot = sum(va[t] * vb[t] for t in common)
        na = math.sqrt(sum(v * v for v in va.values()))
        nb = math.sqrt(sum(v * v for v in vb.values()))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


def build_encoder(backend: str = "auto", model_path: Optional[str] = None,
                  device: Optional[str] = None):
    """
    工厂函数：
      backend="bge"   -> 强制 BGE-M3（加载失败抛异常）
      backend="ngram" -> 强制 NgramEncoder
      backend="auto"  -> 优先 BGE-M3，失败回退 NgramEncoder
    """
    if backend == "ngram":
        return NgramEncoder()
    if backend in ("bge", "auto"):
        try:
            encoder = BGEM3Encoder(model_path or r"D:\alunwen4\models\bge-m3",
                                   device=device)
            # 触发一次真实编码，确认模型可用
            encoder.embed(["encoder warmup"])
            print(f"[Encoder] 使用 BGE-M3: {encoder.model_path}", flush=True)
            return encoder
        except Exception as e:
            if backend == "bge":
                raise RuntimeError(f"BGE-M3 加载失败: {e}") from e
            print(f"[Encoder] BGE-M3 不可用，回退 NgramEncoder: {e}", flush=True)
    return NgramEncoder()
