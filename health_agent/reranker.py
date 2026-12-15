"""Optional local cross-encoder for the final set of retrieved passages."""

from threading import Lock
from typing import Protocol, Sequence


class Reranker(Protocol):
    def score(self, question: str, passages: Sequence[str]) -> list[float]: ...


class LocalReranker:
    def __init__(self, model: str):
        self.model = model
        self._backend = None
        self._lock = Lock()

    def score(self, question: str, passages: Sequence[str]) -> list[float]:
        with self._lock:
            try:
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

                if self._backend is None:
                    tokenizer = AutoTokenizer.from_pretrained(self.model, local_files_only=True)
                    device = "mps" if torch.backends.mps.is_available() else "cpu"
                    encoder = AutoModelForSequenceClassification.from_pretrained(
                        self.model, local_files_only=True, dtype=torch.float16 if device == "mps" else torch.float32)
                    self._backend = tokenizer, encoder.to(device).eval(), device
                tokenizer, encoder, device = self._backend
                encoded = tokenizer([question] * len(passages), list(passages), padding=True,
                                    truncation=True, max_length=512, return_tensors="pt")
                with torch.inference_mode():
                    return encoder(**encoded.to(device)).logits.flatten().float().cpu().tolist()
            except (ImportError, OSError, RuntimeError, ValueError) as error:
                raise ValueError("Local reranker is unavailable.") from error
