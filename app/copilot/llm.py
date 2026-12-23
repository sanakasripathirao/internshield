"""Local Hugging Face causal-LM wrapper (PyTorch backend, CPU-friendly).

The Copilot ships with an extractive RAG mode so the base app stays light.
Setting INTERNSHIELD_COPILOT_LLM=1 enables this local model for planning and
grounded answer synthesis. No listing text or PII leaves the machine.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


class LLMError(RuntimeError):
    pass


class LocalHFLLM:
    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        *,
        max_new_tokens: int = 220,
        num_threads: int | None = None,
        dtype: str = "float32",
    ):
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.num_threads = num_threads or int(os.environ.get("INTERNSHIELD_COPILOT_THREADS", "0") or 0)
        self.dtype_name = dtype
        self._tokenizer: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._lock = threading.Lock()
        self._load_error = ""
        self.load_seconds = 0.0
        self.parameters_millions = 0.0

    @property
    def loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def load(self) -> None:
        if self.loaded:
            return
        with self._lock:
            if self.loaded:
                return
            if self._load_error:
                raise LLMError(self._load_error)
            started = time.perf_counter()
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except Exception as exc:  # noqa: BLE001 - optional dependency
                self._load_error = f"transformers/torch not available: {exc}"
                raise LLMError(self._load_error) from exc
            try:
                if self.num_threads > 0:
                    torch.set_num_threads(self.num_threads)
                dtype = {
                    "float32": torch.float32,
                    "float16": torch.float16,
                    "bfloat16": torch.bfloat16,
                }.get(self.dtype_name, torch.float32)
                tokenizer = AutoTokenizer.from_pretrained(self.model_id)
                model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=dtype)
                model.eval()
                self._torch = torch
                self._tokenizer = tokenizer
                self._model = model
                self.parameters_millions = sum(p.numel() for p in model.parameters()) / 1e6
                self.load_seconds = round(time.perf_counter() - started, 2)
            except Exception as exc:  # noqa: BLE001 - surface a clean fallback
                self._load_error = f"could not load {self.model_id}: {type(exc).__name__}: {exc}"
                raise LLMError(self._load_error) from exc

    def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int | None = None) -> str:
        self.load()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model
        limit = max_new_tokens or self.max_new_tokens
        try:
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        except Exception:
            prompt = "\n\n".join(
                f"{m['role'].upper()}: {m['content']}" for m in messages
            ) + "\n\nASSISTANT:"
        with self._lock:
            with torch.inference_mode():
                inputs = tokenizer(prompt, return_tensors="pt")
                input_ids = inputs["input_ids"]
                # Keep the question and newest context; our prompts are well under this.
                if input_ids.shape[1] > 8192:
                    input_ids = input_ids[:, -8192:]
                attention = torch.ones_like(input_ids)
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
                output = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention,
                    max_new_tokens=limit,
                    do_sample=False,
                    repetition_penalty=1.05,
                    pad_token_id=pad_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                generated = output[0][input_ids.shape[1] :]
                text = tokenizer.decode(generated, skip_special_tokens=True)
        return text.strip()

    def info(self) -> dict:
        return {
            "backend": "transformers+torch",
            "device": "cpu",
            "dtype": self.dtype_name,
            "model_id": self.model_id,
            "loaded": self.loaded,
            "load_seconds": self.load_seconds,
            "parameters_millions": round(self.parameters_millions, 1),
            "max_new_tokens": self.max_new_tokens,
            "error": self._load_error,
        }
