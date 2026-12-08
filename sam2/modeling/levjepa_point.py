"""v9: LeVJEPA video features for the bleeding-point branch (gated residual fusion).

LeVJEPA (arXiv 2608.27395) is a self-supervised *video* ViT-L/16 with block-causal attention
(bidirectional within a frame, causal across frames): the features of frame t depend on frames
<= t only. It is used here as a second, frozen encoder that adds motion context to the
bleeding-point branch only; Hiera, the memory and the mask branch are unchanged.

    F_h : point-branch features of frame t (Hiera + point memory attention), [B, 256, 32, 32]
    F_l : LeVJEPA patch tokens of frame t,                                  [1024, g, g]
    P   = refine(upsample(proj(LayerNorm(F_l))))     -> [B, 256, 32, 32]
    g   = sigmoid(conv1x1([F_h, P]))                 -> [B, 1, 32, 32]   per-pixel gate
    F   = F_h + g * P                                -> point decoder

The last layer of P (``refine``) is zero-initialised, so at the start F == F_h: the network is
exactly the model it was initialised from (v8) and can only learn to use the new features.

The ViT is frozen and NOT a registered submodule: it is not in parameters() / state_dict(), so
checkpoints stay as small as v8 and old training code cannot unfreeze it by accident. It is
loaded from its own .safetensors file (path in model_config.json) and moved to the input's
device on first use.

Long videos: the clip is encoded in causal windows of ``window`` frames with step ``stride``;
each frame keeps the features from the window where it has the most past context. With the
defaults (window 8, stride 4) every frame after the first window sees 4-7 past frames, as in
training (8-frame clips: 0-7 past frames).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

LEVJEPA_DEFAULT_WEIGHTS = '/work/cvcs2026/blood_overflow/weights/levjepa/VideoMix-Large.safetensors'


def load_levjepa_vit(weights):
    from safetensors.torch import load_file
    from sam2.modeling.backbones import levjepa_vit as vt

    vit = vt.vit_large(img_size=224, num_frames=16, tubelet_size=1, use_rope=True, attn_mode='block_causal')
    sd = {k[len('encoder.'):]: v for k, v in load_file(weights).items() if k.startswith('encoder.')}
    if vit.pos_embed is None:  # RoPE: no absolute positional embedding
        sd.pop('pos_embed', None)
    vit.load_state_dict(sd, strict=True)
    vit.eval()
    for p in vit.parameters():
        p.requires_grad_(False)
    print(f"[LeVJEPA] loaded {weights} (ViT-L/16, block-causal, frozen)")
    return vit


class LeVJEPAPointFusion(nn.Module):
    def __init__(self, weights=LEVJEPA_DEFAULT_WEIGHTS, img_size=256, window=8, stride=4, amp=True,
                 vit_dim=1024, dim=256):
        super().__init__()
        assert img_size % 16 == 0, "img_size must be a multiple of the patch size (16)"
        assert 1 <= stride <= window
        self.img_size, self.window, self.stride, self.amp = img_size, window, stride, amp
        self.grid = img_size // 16
        # frozen, not registered (see module docstring)
        object.__setattr__(self, '_vit', load_levjepa_vit(weights))

        self.norm = nn.LayerNorm(vit_dim)
        self.proj = nn.Linear(vit_dim, dim)
        self.refine = nn.Conv2d(dim, dim, kernel_size=3, padding=1)
        nn.init.zeros_(self.refine.weight)
        nn.init.zeros_(self.refine.bias)
        self.gate = nn.Conv2d(2 * dim, 1, kernel_size=1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)  # gate = 0.5 everywhere at the start
        self.last_gate = None           # [B, 1, H, W] of the last fused frame (diagnostics)

    @torch.no_grad()
    def encode_video(self, images):
        """images: [T, 3, H, W], normalised as BlooDet's input (ImageNet mean/std, the same
        normalisation LeVJEPA expects). Returns tokens [T, 1024, g, g] (float16 to save memory)."""
        vit = self._vit
        if next(vit.parameters()).device != images.device:
            vit.to(images.device)
        vit.eval()
        T = images.shape[0]
        x = F.interpolate(images.float(), size=(self.img_size, self.img_size), mode='bilinear',
                          align_corners=False)
        if T <= self.window:
            starts = [0]
        else:
            starts = list(range(0, T - self.window + 1, self.stride))
            if starts[-1] != T - self.window:
                starts.append(T - self.window)
        out = [None] * T
        for s in starts:
            e = min(s + self.window, T)
            clip = x[s:e].permute(1, 0, 2, 3).unsqueeze(0)  # [1, 3, t, H, W]
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.amp and x.is_cuda):
                tok = self._vit(clip)[0, 1:]  # drop [cls]; (t * g * g, D), frame-major
            tok = tok.view(e - s, self.grid, self.grid, -1).permute(0, 3, 1, 2).half()
            for j in range(e - s):
                if out[s + j] is None:  # earliest window = most past context
                    out[s + j] = tok[j]
        return torch.stack(out)

    def forward(self, feat, tokens):
        """feat: [B, C, H, W] point-branch features; tokens: [1024, g, g] for this frame."""
        t = tokens.float().unsqueeze(0) if tokens.dim() == 3 else tokens.float()
        t = self.norm(t.permute(0, 2, 3, 1))                  # [1, g, g, D]
        p = self.proj(t).permute(0, 3, 1, 2)                   # [1, C, g, g]
        p = F.interpolate(p, size=feat.shape[-2:], mode='bilinear', align_corners=False)
        p = self.refine(p).to(feat.dtype)
        if p.shape[0] != feat.shape[0]:
            p = p.expand(feat.shape[0], -1, -1, -1)
        g = torch.sigmoid(self.gate(torch.cat([feat, p], dim=1)))
        self.last_gate = g.detach()
        return feat + g * p
