"""Public Python SDK wrapper for Kihan OS (Pulse).

Exposes high-level text generation, streaming, and loading utilities:
`from inference import Model`
"""

from collections.abc import Generator
from pathlib import Path
from typing import Any

from cortex.model.model import CortexModel
from inference.engine import InferenceEngine
from inference.loader import ModelLoader
from tokenizer.adapter import BPETokenizerAdapter, load_mock_qwen_bpe_rules
from tokenizer.tokenizer import CharacterTokenizer


class Model:
    """The public high-level model API representation for developers."""

    def __init__(
        self, model_instance: CortexModel, model_name: str = "qwen2.5-coder"
    ) -> None:
        self.model = model_instance
        self.name = model_name
        self.engine = InferenceEngine(self.model)

        # Select appropriate tokenizer backend
        if "qwen" in model_name.lower() or "alpha" in model_name.lower():
            self.tokenizer: Any = BPETokenizerAdapter()
            load_mock_qwen_bpe_rules(self.tokenizer)
            # Add fallback IDs for robust offline decode execution on small/untrained weights
            for i in range(128):
                try:
                    self.tokenizer.vocab.get_token(i)
                except KeyError:
                    self.tokenizer.vocab.add_token(f"<{i}>")
        else:
            # Fall back to CharacterTokenizer
            self.tokenizer = CharacterTokenizer()
            self.tokenizer.build(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789\n\t :()[]{}='\"_.,;!+-*/%"
            )
            # Add all possible ids (0 to 127) to avoid decoding KeyError for random model weights in testing
            for i in range(128):
                try:
                    self.tokenizer.vocab.get_token(i)
                except KeyError:
                    self.tokenizer.vocab.add_token(f"<{i}>")

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str = "cpu",
        model_name: str = "qwen2.5-coder",
    ) -> "Model":
        """Factory method to load a model checkpoint from disk."""
        model_instance = ModelLoader.load_model(
            checkpoint_path=checkpoint_path,
            device=device,
            model_name=model_name,
        )
        return cls(model_instance, model_name=model_name)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        stop_sequences: list[str] | None = None,
    ) -> str:
        """Autoregressively generates text from string prompt."""
        input_ids = self.tokenizer.encode(prompt, bos=True)
        return self.engine.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            stop_sequences=stop_sequences,
            tokenizer=self.tokenizer,
        )

    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> Generator[dict[str, Any], None, None]:
        """Streams back token responses step-by-step with real-time statistics."""
        input_ids = self.tokenizer.encode(prompt, bos=True)
        yield from self.engine.generate_stream(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            tokenizer=self.tokenizer,
        )
