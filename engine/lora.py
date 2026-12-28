"""Low-rank adapters for the standalone DINOv2 backbone's fused QKV projections."""

import math
from collections.abc import Iterator

from torch import Tensor, nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        options = {
            "device": base.weight.device,
            "dtype": base.weight.dtype,
            "bias": False,
        }
        self.down = nn.Linear(base.in_features, rank, **options)
        self.up = nn.Linear(rank, base.out_features, **options)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, inputs: Tensor) -> Tensor:
        return self.base(inputs) + self.scale * self.up(self.down(inputs))


def apply_qkv_lora(
    backbone: nn.Module, num_blocks: int, rank: int, alpha: float
) -> None:
    if not 1 <= num_blocks <= len(backbone.blocks):
        raise ValueError(
            f"LoRA block count must be between 1 and {len(backbone.blocks)}."
        )
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError(
            "LoRA rank and alpha must be positive, and alpha must be finite."
        )

    attention_layers = [block.attn for block in backbone.blocks[-num_blocks:]]
    if any(not isinstance(attention.qkv, nn.Linear) for attention in attention_layers):
        raise ValueError("LoRA requires unwrapped linear QKV projections.")
    backbone.requires_grad_(False)
    for attention in attention_layers:
        attention.qkv = LoRALinear(attention.qkv, rank, alpha)


def named_lora_parameters(backbone: nn.Module) -> Iterator[tuple[str, nn.Parameter]]:
    for name, layer in backbone.named_modules():
        if isinstance(layer, LoRALinear):
            yield f"{name}.down.weight", layer.down.weight
            yield f"{name}.up.weight", layer.up.weight


def load_lora_state(backbone: nn.Module, state: dict[str, Tensor]) -> None:
    expected = {name for name, _ in named_lora_parameters(backbone)}
    if not expected or set(state) != expected:
        raise ValueError("Checkpoint LoRA keys do not match the selected QKV adapters.")
    backbone.load_state_dict(state, strict=False)
