"""Model Adapter for Kihan OS.

Maps custom or foundation architectures (e.g. Qwen2.5-Coder) onto Kihan's `CortexModel`
by wrapping/translating parameters and configurations, allowing seamless weight conversion.
"""

from typing import Any

import torch

from cortex.config import CortexConfig
from cortex.model.model import CortexModel


class ModelAdapter:
    """Adapts and loads weights for foundation models into CortexModel structures."""

    @staticmethod
    def map_config_to_cortex(
        model_name: str, overrides: dict[str, Any] | None = None
    ) -> CortexConfig:
        """Translates a foundation model's configuration into a Kihan CortexConfig."""
        overrides = overrides or {}
        if model_name.lower() == "dummy":
            config = CortexConfig(
                num_layers=overrides.get("num_layers", 1),
                hidden_size=overrides.get("hidden_size", 64),
                num_heads=overrides.get("num_heads", 2),
                vocab_size=overrides.get("vocab_size", 128),
                max_seq_len=overrides.get("max_seq_len", 512),
            )
            return config

        if "qwen" in model_name.lower() or model_name.lower() == "default":
            # Return Qwen-compatible or default foundation dimensions suited for CPU/mobile
            config = CortexConfig(
                num_layers=overrides.get("num_layers", 2),
                hidden_size=overrides.get("hidden_size", 128),
                num_heads=overrides.get("num_heads", 4),
                vocab_size=overrides.get(
                    "vocab_size", 151936
                ),  # Standard Qwen-like vocabulary size
                max_seq_len=overrides.get("max_seq_len", 1024),
                pos_type=overrides.get("pos_type", "rope"),
                norm_type=overrides.get("norm_type", "rmsnorm"),
                activation=overrides.get("activation", "swiglu"),
            )
            return config

        raise ValueError(
            f"No adapter mapping found for model architecture: {model_name}"
        )

    @staticmethod
    def convert_state_dict(
        model_name: str,
        source_state_dict: dict[str, torch.Tensor],
        cortex_config: CortexConfig,
    ) -> dict[str, torch.Tensor]:
        """Maps weight names from standard HF/external format to CortexModel state_dict."""
        # For simplicity and robust local testing, if the keys already match CortexModel, return as-is.
        mapped_state_dict: dict[str, torch.Tensor] = {}
        for key, val in source_state_dict.items():
            new_key = key
            # Simple mapping rules
            if "model.embed_tokens.weight" in key or "wte.weight" in key:
                new_key = "embeddings.token_embeddings.weight"
            elif "model.norm.weight" in key or "ln_f.weight" in key:
                new_key = "decoder.final_norm.norm.weight"
            elif "lm_head.weight" in key:
                new_key = "lm_head.weight"

            # Map decoder layers
            if "model.layers." in key:
                parts = key.split(".")
                layer_num = parts[2]
                rest = ".".join(parts[3:])

                # Check for standard attention projections
                if "self_attn.q_proj" in rest:
                    rest = "self_attn.q_proj.weight"
                elif "self_attn.k_proj" in rest:
                    rest = "self_attn.k_proj.weight"
                elif "self_attn.v_proj" in rest:
                    rest = "self_attn.v_proj.weight"
                elif "self_attn.o_proj" in rest:
                    rest = "self_attn.o_proj.weight"

                # Check for standard FFN projections
                elif "mlp.gate_proj" in rest:
                    rest = (
                        "ffn.gate_proj.weight"
                        if hasattr(cortex_config, "activation")
                        and "swiglu" in cortex_config.activation
                        else "ffn.w1.weight"
                    )
                elif "mlp.up_proj" in rest:
                    rest = (
                        "ffn.up_proj.weight"
                        if hasattr(cortex_config, "activation")
                        and "swiglu" in cortex_config.activation
                        else "ffn.w3.weight"
                    )
                elif "mlp.down_proj" in rest:
                    rest = (
                        "ffn.down_proj.weight"
                        if hasattr(cortex_config, "activation")
                        and "swiglu" in cortex_config.activation
                        else "ffn.w2.weight"
                    )

                new_key = f"decoder.layers.{layer_num}.{rest}"

            mapped_state_dict[new_key] = val

        return mapped_state_dict

    @classmethod
    def load_adapted_model(
        cls,
        model_name: str,
        state_dict: dict[str, torch.Tensor],
        overrides: dict[str, Any] | None = None,
    ) -> CortexModel:
        """Instantiates CortexModel with mapped config and converted weights."""
        cortex_config = cls.map_config_to_cortex(model_name, overrides)
        model = CortexModel(cortex_config)

        # Convert state dict
        adapted_state_dict = cls.convert_state_dict(
            model_name, state_dict, cortex_config
        )

        # Load state dict safely, ignoring missing keys if doing partial loads or testing
        model.load_state_dict(adapted_state_dict, strict=False)
        return model
