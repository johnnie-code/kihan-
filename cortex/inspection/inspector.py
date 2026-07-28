"""Inspection utilities for analyzing Cortex model size, FLOPs, and Android suitability."""

from typing import Any

from cortex.model.model import CortexModel


class ModelInspector:
    """Inspects CortexModels to compute memory, FLOPs, and mobile platform compatibility."""

    def __init__(self, model: CortexModel) -> None:
        """Initializes ModelInspector.

        Args:
            model: The CortexModel instance to inspect.
        """
        self.model = model
        self.config = model.config

    def get_summary(self, batch_size: int = 1, seq_len: int = 512) -> dict[str, Any]:
        """Generates a detailed summary of the model's metrics and Android suitability.

        Args:
            batch_size: Batch size used for activation memory estimates.
            seq_len: Sequence length used for activation memory estimates.

        Returns:
            Dictionary containing parameters, layers, memory estimates, FLOPs, and mobile rating.
        """
        total_params = self.model.get_parameter_count()
        trainable_params = self.model.get_trainable_parameter_count()

        # Weights memory (assumed Float32: 4 bytes per param)
        weights_mem_bytes = total_params * 4
        weights_mem_mb = weights_mem_bytes / (1024 * 1024)

        # Approximate activation size for Pre-LN (rough estimate: seq_len * hidden_size * num_layers * bytes)
        # We store activations across multi-head projections, intermediate FFN layers, etc.
        # A standard heuristic is about 10-15 tensors of size (batch_size, seq_len, hidden_size) per layer.
        activation_tensors_factor = 12
        activations_bytes = (
            batch_size
            * seq_len
            * self.config.hidden_size
            * self.config.num_layers
            * activation_tensors_factor
            * 4
        )
        activations_mb = activations_bytes / (1024 * 1024)

        # Heuristic FLOPs calculation per token forward pass
        # 1. Embeddings: V * d (just a lookup, ignored or minor)
        # 2. Attention (for each of the L layers):
        #    - QKV Projections: 3 * 2 * d^2
        #    - Softmax & Dot Product: 2 * d * seq_len (seq_len dependent, but per token is 4 * d * seq_len or similar)
        #    - Output projection: 2 * d^2
        # 3. FFN (for each of the L layers):
        #    - If SwiGLU: 3 * 2 * d * intermediate_size
        #    - If standard GELU: 2 * 2 * d * intermediate_size (where intermediate_size = 4 * d)
        # 4. Output projection head: 2 * d * V
        d = self.config.hidden_size
        v = self.config.vocab_size
        l_layers = self.config.num_layers

        # Calculate intermediate size
        intermediate_size = 4 * d
        if self.config.activation.lower() == "swiglu":
            ffn_flops_per_layer_token = 3 * 2 * d * intermediate_size
        else:
            ffn_flops_per_layer_token = 2 * 2 * d * intermediate_size

        attn_flops_per_layer_token = (3 * 2 * d * d) + (2 * d * seq_len) + (2 * d * d)

        flops_per_token = l_layers * (
            attn_flops_per_layer_token + ffn_flops_per_layer_token
        ) + (2 * d * v)

        # Android Compatibility Assessment
        # Midrange Android devices usually have 4GB-8GB of system RAM.
        # Apps typically get up to 512MB-1.5GB of heap or system allocation before OS memory pressure.
        if weights_mem_mb <= 100.0:
            rating = "Excellent"
            suitability_text = (
                "Highly suitable. The model fits comfortably in RAM on midrange and low-end Android devices. "
                "Local CPU execution is feasible and extremely memory efficient."
            )
        elif weights_mem_mb <= 400.0:
            rating = "Good"
            suitability_text = (
                "Suitable. The model fits in midrange Android devices. Local CPU execution is fast, "
                "but quantization is recommended to reduce battery and memory footprint."
            )
        elif weights_mem_mb <= 1500.0:
            rating = "Moderate"
            suitability_text = (
                "Challenging. Fits on high-end Android devices with 8GB+ RAM. "
                "Quantization (FP16 or INT4/INT8) is strictly required to run locally without out-of-memory crashes."
            )
        else:
            rating = "Poor"
            suitability_text = (
                "Unsuitable. The model is too large for midrange Android devices. "
                "Local mobile execution is not recommended without heavy pruning, quantization, or offloading."
            )

        return {
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "layer_count": l_layers,
            "weights_memory_mb": round(weights_mem_mb, 2),
            "estimated_activation_memory_mb": round(activations_mb, 2),
            "approximate_flops_per_token": flops_per_token,
            "android_compatibility_rating": rating,
            "suitability_assessment": suitability_text,
        }

    def print_report(self, batch_size: int = 1, seq_len: int = 512) -> None:
        """Prints a beautifully formatted inspection report to the console."""
        summary = self.get_summary(batch_size, seq_len)
        print("=" * 60)
        print("KIHAN OS - CORTEX NEURAL INSPECTION REPORT")
        print("=" * 60)
        print("Model Architecture Details:")
        print(f"  - Layers:                   {summary['layer_count']}")
        print(f"  - Total Parameters:         {summary['total_parameters']:,}")
        print(f"  - Trainable Parameters:     {summary['trainable_parameters']:,}")
        print("-" * 60)
        print("Memory Footprint & Speed Estimates:")
        print(f"  - Weights Memory Size:      {summary['weights_memory_mb']:.2f} MB")
        print(
            f"  - Activation Memory Size:   {summary['estimated_activation_memory_mb']:.2f} MB"
        )
        print(
            f"  - Approximate FLOPs/Token:  {summary['approximate_flops_per_token']:,} FLOPs"
        )
        print("-" * 60)
        print("Android / Mobile Platform Suitability:")
        print(
            f"  - Compatibility Rating:     {summary['android_compatibility_rating'].upper()}"
        )
        print(f"  - Assessment: {summary['suitability_assessment']}")
        print("=" * 60)
