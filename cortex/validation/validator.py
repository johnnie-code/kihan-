"""Automated mathematical and structural validation checks for Cortex models."""

import torch

from cortex.exceptions import CortexValidationError
from cortex.model.model import CortexModel


def validate_model_integrity(model: CortexModel) -> dict[str, bool]:
    """Runs automated structural and mathematical sanity checks on a CortexModel instance.

    Checks:
    - Weight finiteness (no NaNs or Infs in parameters).
    - Forward pass output shape correctness.
    - Softmax attention weight distribution sum to 1.0 (with a small tolerance).
    - Causal attention mask compliance (upper triangular must be exactly 0.0).

    Returns:
        Dictionary of check name to pass/fail boolean.

    Raises:
        CortexValidationError: If any of the checks fail structurally.
    """
    model.eval()
    results = {}

    # Check 1: Weight finiteness
    for name, param in model.named_parameters():
        if torch.isnan(param).any():
            msg = f"Weight check failed: NaN detected in parameter '{name}'."
            raise CortexValidationError(msg)
        if torch.isinf(param).any():
            msg = f"Weight check failed: Inf detected in parameter '{name}'."
            raise CortexValidationError(msg)
    results["parameters_finite"] = True

    # Check 2: Forward pass sanity
    batch_size = 2
    seq_len = 8
    input_ids = torch.randint(0, model.config.vocab_size, (batch_size, seq_len))

    try:
        with torch.no_grad():
            logits, attns = model(input_ids, is_causal=True)
    except Exception as err:
        msg = f"Forward pass sanity check failed: {err}"
        raise CortexValidationError(msg) from err

    expected_logits_shape = (batch_size, seq_len, model.config.vocab_size)
    if logits.shape != expected_logits_shape:
        msg = f"Logits shape mismatch: expected {expected_logits_shape}, got {list(logits.shape)}"
        raise CortexValidationError(msg)
    results["forward_pass_shape_correct"] = True

    # Check 3: Softmax sum to 1.0 check
    # Check that attention probabilities for each layer sum to 1.0 over the key dimension (last dim)
    for layer_idx, probs in enumerate(attns):
        # probs shape: (batch_size, num_heads, seq_len, seq_len)
        sums = probs.sum(dim=-1)
        # Verify sums are very close to 1.0
        if not torch.allclose(sums, torch.ones_like(sums), atol=1e-5):
            msg = f"Attention weights check failed: Softmax does not sum to 1.0 in Layer {layer_idx}."
            raise CortexValidationError(msg)
    results["softmax_distribution_valid"] = True

    # Check 4: Causal constraint check
    # In autoregressive causal masking, future tokens cannot be attended to.
    # Therefore, probs[..., i, j] must be exactly 0.0 for j > i.
    for layer_idx, probs in enumerate(attns):
        for i in range(seq_len):
            for j in range(i + 1, seq_len):
                val = probs[..., i, j]
                if not torch.allclose(val, torch.zeros_like(val)):
                    msg = (
                        f"Causal mask check failed: Future leakage detected in "
                        f"Layer {layer_idx} at query position {i} accessing key {j}. "
                        f"Probability is {val.tolist()}"
                    )
                    raise CortexValidationError(msg)
    results["causal_mask_compliant"] = True

    return results
