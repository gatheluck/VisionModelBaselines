"""Frozen Unified RAEv2 LP/AP features from the official DiT, before prediction."""

import torch
from torch import nn
from torch.nn import functional as F


class RAEv2Generator(nn.Module):
    """Take ownership of two initialized official modules. Input is ImageNet-normalized."""

    hidden_size = 2048
    grid_hw = (16, 16)

    def __init__(self, stage1, dit):
        super().__init__()
        encoder = stage1.encoder
        if (stage1.resolution != 256 or stage1.noise_tau != 0 or not stage1.do_normalization
                or stage1.eps != 1e-5 or encoder.model.norm.elementwise_affine
                or tuple(encoder.layer_indices) != tuple(range(11, 24, 2))
                or any(t.shape != (1024, 16, 16) for t in (stage1.latent_mean, stage1.latent_var))):
            raise ValueError("Expected normalized DINOv3-L K7 latents at resolution 256")
        norm = dit.final_layer.norm
        if ((dit.num_enc_blocks, dit.num_dec_blocks, len(dit.blocks)) != (28, 2, 30)
                or dit.s_embedder.num_patches != 256 or type(norm).__name__ != "RMSNorm"
                or norm.eps != 1e-6 or norm.weight.shape != (self.hidden_size,)
                or not torch.isfinite(norm.weight).all()):
            raise ValueError("Expected 28+2 DiT blocks and trained final RMSNorm")
        self.stage1 = stage1.float()
        self.dit = dit.float()
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def _decode(self, latent):
        # Reset once per extraction call, never per image or per video frame.
        rng = torch.Generator(device=latent.device).manual_seed(0)
        noise = torch.randn(latent.shape, dtype=latent.dtype, device=latent.device, generator=rng)
        time = latent.new_full((len(latent),), .1)
        t = time[:, None, None, None]
        mixed = (1 - t) * latent + t * noise
        context = {"context": time.new_full(time.shape, 1000, dtype=torch.long)}
        net = self.dit
        sequence, base = net._build_sequence(mixed, time, context)
        mask = net._build_attn_mask(sequence, context)
        for i in range(28):
            sequence = net.blocks[i](sequence, net.enc_rope, mask)
        conditioning = net.s_projector(F.silu(base + sequence[:, :256]))
        patches = net.x_embedder(mixed)
        for i in (28, 29):
            patches = net.blocks[i](patches, conditioning, net.dec_rope)
        return net.final_layer.norm(patches)

    @torch.no_grad()
    def patch_tokens(self, images):
        if images.ndim != 4 or images.size(1) != 3 or not images.is_floating_point():
            raise ValueError("Expected floating-point BCHW RGB images")
        if self.stage1.training or self.dit.training:
            raise RuntimeError("Both components must remain in evaluation mode")
        with torch.autocast(device_type=images.device.type, enabled=False):
            rgb = images.float()
            mean = rgb.new_tensor([.485, .456, .406])[:, None, None]
            std = rgb.new_tensor([.229, .224, .225])[:, None, None]
            latent = self.stage1.encode((rgb * std + mean).clamp(0, 1))
            if latent.shape != (len(images), 1024, 16, 16) or latent.dtype != torch.float32:
                raise ValueError("Unexpected Stage 1 latent")
            tokens = self._decode(latent)
            if (tokens.shape != (len(images), 256, self.hidden_size)
                    or tokens.dtype != torch.float32 or not torch.isfinite(tokens).all()):
                raise ValueError("Invalid generator features")
            return tokens

    def forward(self, images):
        return self.patch_tokens(images)

    def patch_grid(self, images):
        return self.patch_tokens(images).transpose(1, 2).reshape(len(images), self.hidden_size, *self.grid_hw)

    def global_feat(self, images, normalize=True):
        pooled = self.patch_tokens(images).mean(1)
        return F.normalize(pooled, dim=-1) if normalize else pooled

    def video_frame_tokens(self, clip):
        if clip.ndim != 5 or clip.size(1) != 16:
            raise ValueError("Expected a batch of 16-frame clips in BTCHW order")
        frames = self.global_feat(clip.flatten(0, 1), normalize=False)
        return frames.reshape(len(clip), 16, -1)

    def video_global(self, clip, normalize=True):
        pooled = self.video_frame_tokens(clip).mean(1)
        return F.normalize(pooled, dim=-1) if normalize else pooled
