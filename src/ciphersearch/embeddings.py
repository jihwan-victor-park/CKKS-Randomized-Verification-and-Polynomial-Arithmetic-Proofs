"""Local Matryoshka embeddings: nomic-embed-text-v1.5 through ONNX Runtime.

Everything runs on this machine: an embedding API would see the plaintext query, which
is exactly what this project exists to hide.

Why ONNX and not sentence-transformers: the PyTorch route for this model requires
`trust_remote_code=True` (downloading and running Python from the model repository). The
ONNX file in the same official repository is a static graph: no remote code, no PyTorch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .plaintext import normalize_embeddings

MODEL = "nomic-ai/nomic-embed-text-v1.5"
REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"  # pinned
FULL_DIMENSION = 768
MATRYOSHKA_DIMENSIONS = (768, 512, 256, 128, 64)
MAX_TOKENS = 512  # longer passages are truncated

# The model was trained with these prefixes; omitting them hurts retrieval.
QUERY_PREFIX, DOCUMENT_PREFIX = "search_query: ", "search_document: "


def layer_norm(x: np.ndarray) -> np.ndarray:
    """Parameter-free layer norm (matches torch.nn.functional.layer_norm, eps=1e-5)."""
    centered = x - x.mean(axis=-1, keepdims=True)
    return centered / np.sqrt(x.var(axis=-1, keepdims=True) + 1e-5)


def truncate(full: np.ndarray, dimension: int) -> np.ndarray:
    """Matryoshka step on layer-normed vectors: keep the first coordinates, re-normalize."""
    full = np.asarray(full)
    if not 1 <= dimension <= full.shape[-1]:
        raise ValueError(f"dimension must be in 1..{full.shape[-1]}")
    return normalize_embeddings(full[..., :dimension])


class Embedder:
    def __init__(self, threads: int = 0) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        model = hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION)
        self.session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json", revision=REVISION))
        self.tokenizer.enable_truncation(MAX_TOKENS)
        self.tokenizer.enable_padding()
        self._inputs = {i.name for i in self.session.get_inputs()}

    def _embed(self, texts: list[str], batch_size: int, progress: bool) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together
        out = np.zeros((len(texts), FULL_DIMENSION), dtype=np.float32)
        for start in range(0, len(order), batch_size):
            ids = order[start : start + batch_size]
            enc = self.tokenizer.encode_batch([texts[i] for i in ids])
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": mask, "token_type_ids": np.zeros_like(mask)}
            hidden = self.session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            weights = mask[..., None]
            pooled = (hidden * weights).sum(1) / weights.sum(1)  # mean over real tokens
            out[ids] = layer_norm(pooled)
            if progress and (start // batch_size) % 20 == 0:
                print(f"  embedded {min(start + batch_size, len(texts))}/{len(texts)}", flush=True)
        return out

    def embed_documents(self, texts, batch_size: int = 16, progress: bool = False) -> np.ndarray:
        """Layer-normed 768-d vectors; pass through `truncate` before use."""
        return self._embed([DOCUMENT_PREFIX + t for t in texts], batch_size, progress)

    def embed_queries(self, texts, batch_size: int = 16, progress: bool = False) -> np.ndarray:
        return self._embed([QUERY_PREFIX + t for t in texts], batch_size, progress)


def load_embeddings(directory: Path) -> tuple[np.ndarray, np.ndarray]:
    """(documents, queries), layer-normed and full-dimensional."""
    return np.load(Path(directory) / "documents.npy"), np.load(Path(directory) / "queries.npy")
