from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

PATCH_SIZE = 14
EMBED_DIM = 384
NUM_HEADS = 6
NUM_BLOCKS = 12
NUM_REGISTERS = 4
PRETRAINED_GRID_SIZE = 37
NORM_EPS = 1e-6


class PatchEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(3, EMBED_DIM, kernel_size=PATCH_SIZE, stride=PATCH_SIZE)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(
                "Expected RGB images with shape (batch, 3, height, width)."
            )
        height, width = images.shape[-2:]
        if min(height, width) < PATCH_SIZE or height % PATCH_SIZE or width % PATCH_SIZE:
            raise ValueError(
                f"Image height and width must be positive multiples of {PATCH_SIZE}."
            )

        # Change (batch, features, rows, cols) to (batch, patches, features).
        return self.proj(images).flatten(2).transpose(1, 2)


class SelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(EMBED_DIM, 3 * EMBED_DIM)
        self.proj = nn.Linear(EMBED_DIM, EMBED_DIM)

    def forward(self, tokens: Tensor) -> Tensor:
        batch_size, token_count, _ = tokens.shape
        head_dim = EMBED_DIM // NUM_HEADS
        qkv = self.qkv(tokens).reshape(batch_size, token_count, 3, NUM_HEADS, head_dim)
        # PyTorch attention takes Q, K, and V as (batch, heads, tokens, head_dim).
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        attended = F.scaled_dot_product_attention(query, key, value)
        merged_heads = attended.transpose(1, 2).reshape(
            batch_size, token_count, EMBED_DIM
        )
        return self.proj(merged_heads)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(EMBED_DIM, 4 * EMBED_DIM)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(4 * EMBED_DIM, EMBED_DIM)

    def forward(self, tokens: Tensor) -> Tensor:
        hidden = self.fc1(tokens)
        return self.fc2(self.act(hidden))


class LayerScale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(EMBED_DIM))

    def forward(self, update: Tensor) -> Tensor:
        return update * self.gamma


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(EMBED_DIM, eps=NORM_EPS)
        self.attn = SelfAttention()
        self.ls1 = LayerScale()
        self.norm2 = nn.LayerNorm(EMBED_DIM, eps=NORM_EPS)
        self.mlp = FeedForward()
        self.ls2 = LayerScale()

    def forward(self, tokens: Tensor) -> Tensor:
        tokens = tokens + self.ls1(self.attn(self.norm1(tokens)))
        return tokens + self.ls2(self.mlp(self.norm2(tokens)))


class DinoV2SmallRegisters(nn.Module):
    """ViT-S/14 with the module and parameter names used by the reg4 checkpoint."""

    embed_dim = EMBED_DIM

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbedding()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 1 + PRETRAINED_GRID_SIZE**2, EMBED_DIM)
        )
        self.register_tokens = nn.Parameter(torch.zeros(1, NUM_REGISTERS, EMBED_DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, EMBED_DIM))
        self.blocks = nn.ModuleList(TransformerBlock() for _ in range(NUM_BLOCKS))
        self.norm = nn.LayerNorm(EMBED_DIM, eps=NORM_EPS)

    def position_encoding(self, rows: int, cols: int, dtype: torch.dtype) -> Tensor:
        if (rows, cols) == (PRETRAINED_GRID_SIZE, PRETRAINED_GRID_SIZE):
            return self.pos_embed

        positions = self.pos_embed.float()
        cls_position = positions[:, :1]
        patch_grid = positions[:, 1:].reshape(
            1, PRETRAINED_GRID_SIZE, PRETRAINED_GRID_SIZE, EMBED_DIM
        )
        resized_grid = F.interpolate(
            patch_grid.permute(0, 3, 1, 2),
            size=(rows, cols),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        patch_positions = resized_grid.flatten(2).transpose(1, 2)
        return torch.cat((cls_position, patch_positions), dim=1).to(dtype=dtype)

    def prepare_tokens(self, images: Tensor, masks: Tensor | None = None) -> Tensor:
        patches = self.patch_embed(images)
        if masks is not None:
            if masks.dtype != torch.bool or masks.shape != patches.shape[:2]:
                raise ValueError(
                    "masks must be a boolean tensor of shape (batch, patches)."
                )
            patches = torch.where(
                masks.unsqueeze(-1), self.mask_token.to(patches.dtype), patches
            )

        batch_size = patches.shape[0]
        cls = self.cls_token.expand(batch_size, -1, -1)
        tokens = torch.cat((cls, patches), dim=1)
        rows, cols = (size // PATCH_SIZE for size in images.shape[-2:])
        tokens = tokens + self.position_encoding(rows, cols, tokens.dtype)

        # Registers are inserted after adding positions to CLS and image patches.
        registers = self.register_tokens.expand(batch_size, -1, -1)
        return torch.cat((tokens[:, :1], registers, tokens[:, 1:]), dim=1)

    def forward_features(self, images: Tensor, masks: Tensor | None = None):
        tokens = self.prepare_tokens(images, masks)
        for block in self.blocks:
            tokens = block(tokens)

        normalized = self.norm(tokens)
        patch_start = 1 + NUM_REGISTERS
        return {
            "x_norm_clstoken": normalized[:, 0],
            "x_norm_regtokens": normalized[:, 1:patch_start],
            "x_norm_patchtokens": normalized[:, patch_start:],
            "x_prenorm": tokens,
            "masks": masks,
        }

    def forward(self, images: Tensor) -> Tensor:
        return self.forward_features(images)["x_norm_clstoken"]


def load_model(weight_path: Path) -> DinoV2SmallRegisters:
    model = DinoV2SmallRegisters()
    state_dict = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    return model
