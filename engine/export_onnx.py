"""Offline export only. The native detector consumes normalized patch tokens."""

from .detect import ASSETS, Detector, cv, np, torch, F
from .lora import LoRALinear
import onnx


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        for block in model.blocks:
            qkv = block.attn.qkv
            if isinstance(qkv, LoRALinear):
                qkv.base.weight.add_(qkv.scale * (qkv.up.weight @ qkv.down.weight))
                block.attn.qkv = qkv.base
        self.model = model
        self.register_buffer("position", model.position_encoding(16, 16, torch.float32))

    def forward(self, images):
        m = self.model
        patches = m.patch_embed(images)
        cls = m.cls_token.expand(images.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1) + self.position
        registers = m.register_tokens.expand(images.shape[0], -1, -1)
        tokens = torch.cat((tokens[:, :1], registers, tokens[:, 1:]), dim=1)
        for block in m.blocks:
            tokens = block(tokens)
        return F.normalize(m.norm(tokens)[:, 5:], dim=-1)


@torch.no_grad()
def export():
    torch.set_num_threads(4)
    net = Detector().net.cpu().eval()
    x = torch.randn(2, 3, 224, 224)
    before = F.normalize(net.forward_features(x)["x_norm_patchtokens"], dim=-1)
    model = Encoder(net).eval()
    err = (before - model(x)).abs().max().item()
    print("LoRA fusion max error", err)
    assert err < 1e-4
    path = ASSETS / "dino.onnx"
    torch.onnx.export(
        model,
        x,
        str(path),
        input_names=["images"],
        output_names=["patches"],
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(str(path))
    for p in ASSETS.glob("*.npz"):
        with np.load(p) as data:
            for key in ("med", "t", "m"):
                out = p.with_name(f"{p.stem}_{key}.png")
                out.write_bytes(cv.imencode(".png", data[key])[1].tobytes())
    print("Checked", path)


if __name__ == "__main__":
    export()
