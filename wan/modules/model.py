# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
import math
import copy
import torch
import torch.nn as nn
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin
from einops import repeat
from collections import OrderedDict
from .attention import flash_attention

__all__ = ['WanModel']


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


# @amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


# @amp.autocast(enabled=False)
def rope_apply(x, grid_sizes, freqs):
    n, c = x.size(2), x.size(3) // 2

    # split freqs
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    # loop over samples
    output = []
    for i, (f, h, w) in enumerate(grid_sizes.tolist()):
        seq_len = f * h * w

        # precompute multipliers
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float64).reshape(
            seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)

        # apply rotary embedding
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        # append to collection
        output.append(x_i)
    return torch.stack(output).type_as(x)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return super().forward(x).type_as(x)


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, seq_lens, grid_sizes, freqs):
        r"""
        Args:
            x(Tensor): Shape [B, L, num_heads, C / num_heads]
            seq_lens(Tensor): Shape [B]
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            q = self.norm_q(self.q(x)).view(b, s, n, d)
            k = self.norm_k(self.k(x)).view(b, s, n, d)
            v = self.v(x).view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)

        x = flash_attention(
            q=rope_apply(q, grid_sizes, freqs),
            k=rope_apply(k, grid_sizes, freqs),
            v=v,
            k_lens=seq_lens,
            window_size=self.window_size)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanT2VCrossAttention(WanSelfAttention):

    def forward(self, x, context, context_lens, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)

        if crossattn_cache is not None:
            if not crossattn_cache["is_init"]:
                crossattn_cache["is_init"] = True
                k = self.norm_k(self.k(context)).view(b, -1, n, d)
                v = self.v(context).view(b, -1, n, d)
                crossattn_cache["k"] = k
                crossattn_cache["v"] = v
            else:
                k = crossattn_cache["k"]
                v = crossattn_cache["v"]
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)

        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanGanCrossAttention(WanSelfAttention):

    def forward(self, x, context, crossattn_cache=None):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
            crossattn_cache (List[dict], *optional*): Contains the cached key and value tensors for context embedding.
        """
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        qq = self.norm_q(self.q(context)).view(b, 1, -1, d)

        kk = self.norm_k(self.k(x)).view(b, -1, n, d)
        vv = self.v(x).view(b, -1, n, d)

        # compute attention
        x = flash_attention(qq, kk, vv)

        # output
        x = x.flatten(2)
        x = self.o(x)
        return x


class WanI2VCrossAttention(WanSelfAttention):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        super().__init__(dim, num_heads, window_size, qk_norm, eps)

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        # self.alpha = nn.Parameter(torch.zeros((1, )))
        self.norm_k_img = WanRMSNorm(
            dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            context(Tensor): Shape [B, L2, C]
            context_lens(Tensor): Shape [B]
        """
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        k = self.norm_k(self.k(context)).view(b, -1, n, d)
        v = self.v(context).view(b, -1, n, d)
        k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        v_img = self.v_img(context_img).view(b, -1, n, d)
        img_x = flash_attention(q, k_img, v_img, k_lens=None)
        # compute attention
        x = flash_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


WAN_CROSSATTENTION_CLASSES = {
    't2v_cross_attn': WanT2VCrossAttention,
    'i2v_cross_attn': WanI2VCrossAttention,
}

# check1
class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
                                          eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WAN_CROSSATTENTION_CLASSES[cross_attn_type](dim,
                                                                      num_heads,
                                                                      (-1, -1),
                                                                      qk_norm,
                                                                      eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        if_warp_cond=False,
        cond_process_layer=None,
        projed_rgb_latents=None,
        projed_mask_latents=None,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation + e).chunk(6, dim=1)
        # assert e[0].dtype == torch.float32

        if if_warp_cond and cond_process_layer is not None and projed_rgb_latents is not None and projed_mask_latents is not None:
            x = cond_process_layer(projed_rgb_latents, x, projed_mask_latents)

        # self-attention
        y = self.self_attn(
            self.norm1(x) * (1 + e[1]) + e[0], seq_lens, grid_sizes,
            freqs)
        # with amp.autocast(dtype=torch.float32):
        x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context, context_lens, e):
            x = x + self.cross_attn(self.norm3(x), context, context_lens)
            y = self.ffn(self.norm2(x) * (1 + e[4]) + e[3])
            # with amp.autocast(dtype=torch.float32):
            x = x + y * e[5]
            return x

        x = cross_attn_ffn(x, context, context_lens, e)
        return x


class GanAttentionBlock(nn.Module):

    def __init__(self,
                 dim=1536,
                 ffn_dim=8192,
                 num_heads=12,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        # self.norm1 = WanLayerNorm(dim, eps)
        # self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm,
        #   eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()

        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        self.cross_attn = WanGanCrossAttention(dim, num_heads,
                                               (-1, -1),
                                               qk_norm,
                                               eps)

        # modulation
        # self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

    def forward(
        self,
        x,
        context,
        # seq_lens,
        # grid_sizes,
        # freqs,
        # context,
        # context_lens,
    ):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
            e(Tensor): Shape [B, 6, C]
            seq_lens(Tensor): Shape [B], length of each sequence in batch
            grid_sizes(Tensor): Shape [B, 3], the second dimension contains (F, H, W)
            freqs(Tensor): Rope freqs, shape [1024, C / num_heads / 2]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        # e = (self.modulation + e).chunk(6, dim=1)
        # assert e[0].dtype == torch.float32

        # # self-attention
        # y = self.self_attn(
        #     self.norm1(x) * (1 + e[1]) + e[0], seq_lens, grid_sizes,
        #     freqs)
        # # with amp.autocast(dtype=torch.float32):
        # x = x + y * e[2]

        # cross-attention & ffn function
        def cross_attn_ffn(x, context):
            token = context + self.cross_attn(self.norm3(x), context)
            y = self.ffn(self.norm2(token)) + token  # * (1 + e[4]) + e[3])
            # with amp.autocast(dtype=torch.float32):
            # x = x + y * e[5]
            return y

        x = cross_attn_ffn(x, context)
        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation + e.unsqueeze(1)).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class RegisterTokens(nn.Module):
    def __init__(self, num_registers: int, dim: int):
        super().__init__()
        self.register_tokens = nn.Parameter(torch.randn(num_registers, dim) * 0.02)
        self.rms_norm = WanRMSNorm(dim, eps=1e-6)

    def forward(self):
        return self.rms_norm(self.register_tokens)

    def reset_parameters(self):
        nn.init.normal_(self.register_tokens, std=0.02)


class SiLUFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, grad_output):
        x, = ctx.saved_tensors
        sig = torch.sigmoid(x)
        return grad_output * (sig * (1 + x * (1 - sig)))

class SiLU(torch.nn.Module):
    def forward(self, x):
        return SiLUFunction.apply(x)

class GroupedMLP(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_groups=4):
        super().__init__()
        # 增加一个对 hidden_dim 的断言
        assert in_dim % num_groups == 0, "in_dim must be divisible by num_groups"
        assert hidden_dim % num_groups == 0, "hidden_dim must be divisible by num_groups"
        assert out_dim % num_groups == 0, "out_dim must be divisible by num_groups"

        self.in_group_dim = in_dim
        self.hidden_group_dim = hidden_dim
        self.out_group_dim = out_dim

        self.linear1 = torch.nn.Conv1d(self.in_group_dim, self.hidden_group_dim, kernel_size=1, groups=num_groups)
        self.linear2 = torch.nn.Conv1d(self.hidden_group_dim, self.out_group_dim, kernel_size=1, groups=num_groups)
        self.act = SiLU()

    def forward(self, x):
        # x: (B, T, in_dim)
        x = x.permute(0, 2, 1).contiguous() # B, in_dim, T
        x = self.linear1(x)
        x = self.act(x)
        x = self.linear2(x)
        x = x.permute(0, 2, 1).contiguous() # B, out_dim, T
        return x

class WarpCondEmbedder(torch.nn.Module):
    def __init__(self, transformer):
        super().__init__()
        original_patch_embedding = transformer.patch_embedding
        # the rest of module is for projected point map and rgb, included here in type_embedder for convenience, but nothing to do with it.
        if transformer.config.in_dim == 48:
            # if the transformer is  Wan2.2-5B TI2V, copy the original patch embedding
            self.projed_rgb_patch_embedding = copy.deepcopy(original_patch_embedding)
        elif transformer.config.in_dim == 36:
            # if the transformer is Wan2.1-14B I2V or Wan2.1-1.3B I2V, copy the first 16 channels of the original patch embedding
            self.projed_rgb_patch_embedding = torch.nn.Conv3d(16, transformer.patch_embedding.out_channels, kernel_size=transformer.patch_embedding.kernel_size, stride=transformer.patch_embedding.stride)
            # copy from the first 16 channels of 36 channels, copy the original patch embedding
            # print(original_patch_embedding.weight.data.shape)

            # self.projed_rgb_patch_embedding.weight.data.copy_(
            #     original_patch_embedding.weight.data[:, :16, :, :, :]
            # )
            
            self.projed_rgb_patch_embedding.weight.data.zero_()
            self.projed_rgb_patch_embedding.bias.data.zero_()

        # self.projed_mask_patch_embedding = copy.deepcopy(original_patch_embedding)
        if transformer.config.out_dim == 48:
            self.projed_mask_patch_embedding = torch.nn.Conv3d(1024, transformer.patch_embedding.out_channels, kernel_size=transformer.patch_embedding.kernel_size, stride=transformer.patch_embedding.stride)
        else:
            self.projed_mask_patch_embedding = torch.nn.Conv3d(256, transformer.patch_embedding.out_channels, kernel_size=transformer.patch_embedding.kernel_size, stride=transformer.patch_embedding.stride)

        self.projed_mask_patch_embedding.weight.data.zero_()
        self.projed_mask_patch_embedding.bias.data.zero_()

        # split_blocks = len(transformer.blocks) // 4
        # split_blocks = 13
        if len(transformer.blocks) == 40:
            split_blocks = 13
            downsample_ratio = 4
            group_num = 4
        if len(transformer.blocks) == 30:
            # split_blocks = len(transformer.blocks) // 2
            # split_blocks = len(transformer.blocks)
            # split_blocks = 20
            split_blocks = 10
            # downsample_ratio = 1
            # group_num = 1
            downsample_ratio = 1
            group_num = 1


        class Fuser(torch.nn.Module):
            def __init__(self, ):
                super().__init__()
                C = transformer.patch_embedding.out_channels
                self.layer_norm_in = torch.nn.LayerNorm(2*C)
                # self.layer_norm_in_scale = torch.nn.LayerNorm(2*C)
                # self.layer_norm_in_shift = torch.nn.LayerNorm(2*C)
                # self.layer_norm_in_gate = torch.nn.LayerNorm(2*C)
                # self.scale_proj = GroupedMLP(2*C, C, C, num_groups=1)
                # self.shift_proj = GroupedMLP(2*C, C, C, num_groups=1)
                # self.gate_proj = GroupedMLP(2*C, C, C, num_groups=1)
                self.proj = GroupedMLP(2*C, C, 3*C, num_groups=1)
                self.layer_norm = torch.nn.LayerNorm(transformer.patch_embedding.out_channels, elementwise_affine=False, eps=1e-6)

                # self.scale_proj.linear2.weight.data.zero_()  # zero initialize the type embedder
                # self.shift_proj.linear2.weight.data.zero_()  # zero initialize the type embedder
                # self.gate_proj.linear2.weight.data.zero_()  # zero initialize the type embedder
                # self.scale_proj.linear2.bias.data.zero_()  # zero initialize the type embedder
                # self.shift_proj.linear2.bias.data.zero_()  # zero initialize the type embedder
                # self.gate_proj.linear2.bias.data.zero_()  # zero initialize the type embedder
                self.proj.linear2.weight.data.zero_()  # zero initialize the type embedder
                self.proj.linear2.bias.data.zero_()  # zero initialize the type embedder
                    
            # @torch.compile
            def forward(self, projed_ptmap, hidden_states_ptmap_noisy, projed_mask_latents):
                if projed_mask_latents is None and projed_ptmap is None:
                    # pseudo zero gradient to avoid empty gradient of DDP gather
                    dummy = 0.0
                    for p in self.layer_norm_in.parameters():
                        dummy = dummy + p.mean() * 0.0
                    for p in self.proj.parameters():
                        dummy = dummy + p.mean() * 0.0
                    hidden_states_ptmap_noisy = hidden_states_ptmap_noisy + dummy
                    return hidden_states_ptmap_noisy
                x = self.layer_norm_in(torch.cat([projed_ptmap, projed_mask_latents], dim=2))
                # scale = self.scale_proj(self.layer_norm_in_scale(torch.cat([projed_ptmap, projed_mask_latents], dim=2)))
                # shift = self.shift_proj(self.layer_norm_in_shift(torch.cat([projed_ptmap, projed_mask_latents], dim=2)))
                # gate = self.gate_proj(self.layer_norm_in_gate(torch.cat([projed_ptmap, projed_mask_latents], dim=2)))
                scale, shift, gate = self.proj(x).chunk(3, dim=-1)
                gate = torch.tanh(gate)
                # hidden_states_ptmap_noisy = hidden_states_ptmap_noisy + (self.layer_norm(hidden_states_ptmap_noisy) * (1. + scale) + shift) * gate
                hidden_states_ptmap_noisy = hidden_states_ptmap_noisy + (self.layer_norm(projed_ptmap) * (1. + scale) + shift) * gate
                return hidden_states_ptmap_noisy

        self.projed_rgb_fuser_list = torch.nn.ModuleList([Fuser() for _ in range(split_blocks)])
        # for i in range(split_blocks, len(transformer.blocks)):
        #     self.projed_rgb_fuser_list.append(torch.nn.Identity())

        # # re-permute
        # stride = 2
        # end_idx = stride * split_blocks
        # permute_idx = torch.zeros(len(transformer.blocks), dtype=torch.long)
        # fuser_mask = [False] * len(transformer.blocks)
        # fuser_mask[0:end_idx:stride] = [True] * len(fuser_mask[0:end_idx:stride])
        # rest_mask = [not x for x in fuser_mask]
        # permute_idx[fuser_mask] = torch.arange(len(permute_idx[fuser_mask]))
        # permute_idx[rest_mask] = torch.arange(len(permute_idx[fuser_mask]), len(permute_idx))
        # print(permute_idx)
        # permute_idx = permute_idx.tolist()
        # self.projed_ptmap_fuser_list = torch.nn.ModuleList([self.projed_ptmap_fuser_list[i] for i in permute_idx])
        # self.projed_rgb_fuser_list = torch.nn.ModuleList([self.projed_rgb_fuser_list[i] for i in permute_idx])
        
        # else:
        #     self.projed_rgb_patch_embedding = projed_rgb_patch_embedding
        #     self.projed_mask_patch_embedding = projed_mask_patch_embedding
        #     self.projed_rgb_fuser_list = projed_rgb_fuser_list

    def forward(self, projed_rgb_fuser, projed_rgb, hidden_states_rgb_noisy, projed_mask_latents):
        if isinstance(projed_rgb_fuser, torch.nn.Identity):
            return hidden_states_rgb_noisy
        return projed_rgb_fuser(projed_rgb, hidden_states_rgb_noisy, projed_mask_latents)



class WanModel(ModelMixin, ConfigMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']
    # _no_split_modules = ['WanAttentionBlock', 'WarpCondEmbedder']
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(self,
                 model_type='t2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 if_warp_cond=False):
        r"""
        Initialize the diffusion model backbone.

        Args:
            model_type (`str`, *optional*, defaults to 't2v'):
                Model variant - 't2v' (text-to-video) or 'i2v' (image-to-video)
            patch_size (`tuple`, *optional*, defaults to (1, 2, 2)):
                3D patch dimensions for video embedding (t_patch, h_patch, w_patch)
            text_len (`int`, *optional*, defaults to 512):
                Fixed length for text embeddings
            in_dim (`int`, *optional*, defaults to 16):
                Input video channels (C_in)
            dim (`int`, *optional*, defaults to 2048):
                Hidden dimension of the transformer
            ffn_dim (`int`, *optional*, defaults to 8192):
                Intermediate dimension in feed-forward network
            freq_dim (`int`, *optional*, defaults to 256):
                Dimension for sinusoidal time embeddings
            text_dim (`int`, *optional*, defaults to 4096):
                Input dimension for text embeddings
            out_dim (`int`, *optional*, defaults to 16):
                Output video channels (C_out)
            num_heads (`int`, *optional*, defaults to 16):
                Number of attention heads
            num_layers (`int`, *optional*, defaults to 32):
                Number of transformer blocks
            window_size (`tuple`, *optional*, defaults to (-1, -1)):
                Window size for local attention (-1 indicates global attention)
            qk_norm (`bool`, *optional*, defaults to True):
                Enable query/key normalization
            cross_attn_norm (`bool`, *optional*, defaults to False):
                Enable cross-attention normalization
            eps (`float`, *optional*, defaults to 1e-6):
                Epsilon value for normalization layers
        """

        super().__init__()

        assert model_type in ['t2v', 'i2v']
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.local_attn_size = 21

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 't2v_cross_attn' if model_type == 't2v' else 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps)
            for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        # buffers (don't use register_buffer otherwise dtype will be changed in to())
        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)

        # initialize weights
        self.init_weights()

        if if_warp_cond:
            self.warp_cond_embedder = WarpCondEmbedder(transformer=self)
            self.if_warp_cond = True
        else:
            self.warp_cond_embedder = None
            self.if_warp_cond = False
        self.gradient_checkpointing = False

    def _set_gradient_checkpointing(self, module, value=False):
        self.gradient_checkpointing = value

    def forward(
        self,
        *args,
        **kwargs
    ):
        # if kwargs.get('classify_mode', False) is True:
        # kwargs.pop('classify_mode')
        # return self._forward_classify(*args, **kwargs)
        # else:
        results = self._forward(*args, **kwargs)
        # print("Forward completed, shape of results:", results.shape)
        return results
        # return self._forward(*args, **kwargs)

    def _forward(
        self,
        x,
        t,
        context,
        seq_len,
        classify_mode=False,
        concat_time_embeddings=False,
        register_tokens=None,
        cls_pred_branch=None,
        gan_ca_blocks=None,
        clip_fea=None,
        y=None,
        project_imgs=None,
        project_masks=None,
    ):
        r"""
        Forward pass through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x
            projed_rgb_latents (list[Tensor]):
                List of projected RGB latents, each with shape [B, C, F, H, W]
            projed_mask_latents (list[Tensor]):
                List of projected mask latents, each with shape [B, C, F, H, W]

        Returns:
            List[Tensor]:
                List of denoised video tensors with original input shapes [C_out, F, H / 8, W / 8]
        """
        projed_rgb_latents = project_imgs
        projed_mask_latents = project_masks

        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        #
        if y is not None:
            x = [torch.cat([u.squeeze(0), v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # process the warped control signals
        if self.if_warp_cond:
            if projed_rgb_latents is not None and projed_mask_latents is not None:
                projed_rgb_latents = self.projed_rgb_patch_embedding(projed_rgb_latents)
                projed_rgb_latents = projed_rgb_latents.flatten(2).transpose(1, 2)
                projed_mask_latents = self.projed_mask_patch_embedding(projed_mask_latents)
                projed_mask_latents = projed_mask_latents.flatten(2).transpose(1, 2)
            # else:
            #     # pseudo zero gradient to avoid empty gradient of DDP gather
            #     dummy = 0.0
            #     for p in self.warp_cond_embedder.projed_rgb_patch_embedding.parameters():
            #         dummy = dummy + p.mean() * 0.0
            #     for p in self.warp_cond_embedder.projed_mask_patch_embedding.parameters():
            #         dummy = dummy + p.mean() * 0.0
            #     hidden_states = hidden_states + dummy


        # time embeddings
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))
        # img clip feature
        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            if_warp_cond=self.if_warp_cond,
            projed_rgb_latents=projed_rgb_latents,
            projed_mask_latents=projed_mask_latents,
            )

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        # TODO: Tune the number of blocks for feature extraction
        final_x = None
        if classify_mode:
            assert register_tokens is not None
            assert gan_ca_blocks is not None
            assert cls_pred_branch is not None

            final_x = []
            registers = repeat(register_tokens(), "n d -> b n d", b=x.shape[0])
            # x = torch.cat([registers, x], dim=1)

        gan_idx = 0
        for ii, block in enumerate(self.blocks):
            if self.projed_rgb_fuser_list is not None and ii < len(self.projed_rgb_fuser_list):
                kwargs['cond_process_layer'] = self.projed_rgb_fuser_list[ii]
            else:
                kwargs['cond_process_layer'] = None
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

            if classify_mode and ii in [13, 21, 29]:
                gan_token = registers[:, gan_idx: gan_idx + 1]
                final_x.append(gan_ca_blocks[gan_idx](x, gan_token))
                gan_idx += 1

        if classify_mode:
            final_x = torch.cat(final_x, dim=1)
            if concat_time_embeddings:
                final_x = cls_pred_branch(torch.cat([final_x, 10 * e[:, None, :]], dim=1).view(final_x.shape[0], -1))
            else:
                final_x = cls_pred_branch(final_x.view(final_x.shape[0], -1))

        # head
        x = self.head(x, e)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        if classify_mode:
            return torch.stack(x), final_x

        return torch.stack(x)

    def _forward_classify(
        self,
        x,
        t,
        context,
        seq_len,
        register_tokens,
        cls_pred_branch,
        clip_fea=None,
        y=None,
    ):
        r"""
        Feature extraction through the diffusion model

        Args:
            x (List[Tensor]):
                List of input video tensors, each with shape [C_in, F, H, W]
            t (Tensor):
                Diffusion timesteps tensor of shape [B]
            context (List[Tensor]):
                List of text embeddings each with shape [L, C]
            seq_len (`int`):
                Maximum sequence length for positional encoding
            clip_fea (Tensor, *optional*):
                CLIP image features for image-to-video mode
            y (List[Tensor], *optional*):
                Conditional video inputs for image-to-video mode, same shape as x

        Returns:
            List[Tensor]:
                List of video features with original input shapes [C_block, F, H / 8, W / 8]
        """
        if self.model_type == 'i2v':
            assert clip_fea is not None and y is not None
        # params
        device = self.patch_embedding.weight.device
        if self.freqs.device != device:
            self.freqs = self.freqs.to(device)

        if y is not None:
            x = [torch.cat([u, v], dim=0) for u, v in zip(x, y)]

        # embeddings
        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x])
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        assert seq_lens.max() <= seq_len
        x = torch.cat([
            torch.cat([u, u.new_zeros(1, seq_len - u.size(1), u.size(2))],
                      dim=1) for u in x
        ])

        # time embeddings
        # with amp.autocast(dtype=torch.float32):
        e = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, t).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        # assert e.dtype == torch.float32 and e0.dtype == torch.float32

        # context
        context_lens = None
        context = self.text_embedding(
            torch.stack([
                torch.cat(
                    [u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                for u in context
            ]))

        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)  # bs x 257 x dim
            context = torch.concat([context_clip, context], dim=1)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens)

        def create_custom_forward(module):
            def custom_forward(*inputs, **kwargs):
                return module(*inputs, **kwargs)
            return custom_forward

        # TODO: Tune the number of blocks for feature extraction
        for block in self.blocks[:16]:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                x = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(block),
                    x, **kwargs,
                    use_reentrant=False,
                )
            else:
                x = block(x, **kwargs)

        # unpatchify
        x = self.unpatchify(x, grid_sizes, c=self.dim // 4)
        return torch.stack(x)

    def unpatchify(self, x, grid_sizes, c=None):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim if c is None else c
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)


# TODO (rcw): test forward
if __name__ == "__main__":
    model = WanModel.from_pretrained("/mnt/petrelfs/renchengwei/FramePack_test/finetrainers/ckpt/Wan2.1-Fun-V1.1-1.3B-InP/")
    model = model.to(torch.bfloat16)
    print("WanModel dtype:", model.patch_embedding.weight.dtype)
    print("WanModel warp_cond_embedder dtype:", model.warp_cond_embedder.projed_rgb_patch_embedding.weight.dtype)
    model.eval()
    model.to("cuda")
    print(model)

    # test forward
    with torch.no_grad():
        x = torch.randn(16, 21, 28, 48).to("cuda")
        y = torch.randn(20, 21, 28, 48).to("cuda")
        projed_rgb_latents = torch.randn(1, 16, 21, 28, 48).to("cuda")
        projed_mask_latents = torch.randn(1, 256, 21, 28, 48).to("cuda")
        clip_fea = torch.randn(1, 257, 1280).to("cuda")       
        # All the arguments for forward
        # x,
        # t,
        # context,
        # seq_len,
        # classify_mode=False,
        # concat_time_embeddings=False,
        # register_tokens=None,
        # cls_pred_branch=None,
        # gan_ca_blocks=None,
        # clip_fea=None,
        # y=None,
        # projed_rgb_latents=None,
        # projed_mask_latents=None,
        in_dict = {
            "x": [x],
            "y": [y],
            "clip_fea": clip_fea,
            "t": torch.tensor([1000]).to("cuda"),
            "context": [torch.randn(32, 4096).to("cuda")],
            "seq_len": 21 * (28 // 2) * (48 // 2),
            "projed_imgs": projed_rgb_latents,
            "projed_masks": projed_mask_latents,
        }
        out = model.forward(**in_dict)
        print("Forward dict: ")
        for k, v in in_dict.items():
            if isinstance(v, list):
                for i, vv in enumerate(v):
                    print(f"{k}[{i}]: {vv.shape}")
            elif isinstance(v, torch.Tensor):
                print(f"{k}: {v.shape}")
            else:
                print(f"{k}: {v}")
        print("Forward output: ", out.shape)