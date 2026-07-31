"""Inference and Sampling engine for Kihan OS (Pulse).

Coordinates Greedy, Temperature, Top-K, and Top-P decoding sampling algorithms
coupled with native streaming and runtime performance telemetry metrics.
"""

import time
from collections.abc import Generator
from typing import Any

import torch

from cortex.model.model import CortexModel


class InferenceEngine:
    """Core text generation execution engine for CortexModels."""

    def __init__(self, model: CortexModel) -> None:
        self.model = model

    def sample(
        self,
        logits: torch.Tensor,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> int:
        """Applies advanced sampling filters (Temp, Top-K, Nucleus Top-P) on final logits."""
        # Logits assumed shape (vocab_size)
        if temperature == 0.0:
            return int(torch.argmax(logits).item())

        logits = logits / temperature

        # Apply Top-K
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[-1]] = -float("Inf")

        # Apply Top-P (Nucleus)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )

            # Remove tokens with cumulative probability above top_p (but keep the first one)
            sorted_indices_to_remove = cumulative_probs > top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[
                ..., :-1
            ].clone()
            sorted_indices_to_remove[..., 0] = False

            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[indices_to_remove] = -float("Inf")

        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        return int(next_token.item())

    def generate(
        self,
        input_ids: list[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        stop_sequences: list[str] | None = None,
        tokenizer: Any = None,
    ) -> str:
        """Autoregressively generates text from starting tokens and returns decoded string."""
        generated = list(input_ids)
        stop_sequences = stop_sequences or []

        # Convert to tensor
        device = next(self.model.parameters()).device
        self.model.eval()

        with torch.no_grad():
            for _ in range(max_new_tokens):
                inp = torch.tensor([generated], device=device)
                logits, _ = self.model(inp)
                # Take final step logits
                next_token_logits = logits[0, -1, :]

                next_token = self.sample(
                    next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                generated.append(next_token)

                if tokenizer is not None:
                    # Check stop sequences
                    current_text = tokenizer.decode(generated, skip_special=True)
                    if any(stop_seq in current_text for stop_seq in stop_sequences):
                        break

                if next_token == 3:  # EOS_ID
                    break

        if tokenizer is not None:
            try:
                return tokenizer.decode(generated[len(input_ids) :], skip_special=True)
            except Exception:
                return "".join(f"<{t}>" for t in generated[len(input_ids) :])
        return str(generated[len(input_ids) :])

    def generate_stream(
        self,
        input_ids: list[int],
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
        tokenizer: Any = None,
    ) -> Generator[dict[str, Any], None, None]:
        """Streams text token-by-token alongside statistics (elapsed seconds, TPS)."""
        generated = list(input_ids)
        device = next(self.model.parameters()).device
        self.model.eval()

        start_time = time.perf_counter()
        tokens_generated = 0

        with torch.no_grad():
            for _i in range(max_new_tokens):
                inp = torch.tensor([generated], device=device)
                logits, _ = self.model(inp)
                next_token_logits = logits[0, -1, :]

                next_token = self.sample(
                    next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                generated.append(next_token)
                tokens_generated += 1

                elapsed = time.perf_counter() - start_time
                tps = tokens_generated / max(0.0001, elapsed)

                token_str = str(next_token)
                if tokenizer is not None:
                    try:
                        token_str = tokenizer.decode([next_token], skip_special=True)
                    except Exception:
                        token_str = f"<{next_token}>"

                yield {
                    "token": token_str,
                    "id": next_token,
                    "stats": {
                        "tokens_generated": tokens_generated,
                        "elapsed_seconds": elapsed,
                        "tokens_per_second": tps,
                    },
                }

                if next_token == 3:  # EOS_ID
                    break
