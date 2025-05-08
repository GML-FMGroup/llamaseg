from dataclasses import dataclass
from typing import Optional, List


import torch
import torch.nn as nn
from torch.nn import functional as F
from utils.drop_path import DropPath


def find_multiple(n: int, k: int):
    if n % k == 0:
        return n
    return n + k - (n % k)

@dataclass
class ModelArgs:
    dim: int = 4096
    n_layer: int = 32
    n_head: int = 32
    n_kv_head: Optional[int] = None
    multiple_of: int = 256  # make SwiGLU hidden layer size multiple of large power of 2
    ffn_dim_multiplier: Optional[float] = None
    rope_base: float = 10000
    norm_eps: float = 1e-5
    initializer_range: float = 0.02
    
    attn_dropout_p: float = 0.0
    resid_dropout_p: float = 0.1
    ffn_dropout_p: float = 0.1
    drop_path_rate: float = 0.0

    text_token_num: int = 120
    text_feature_dim: int = 1024
    
    image_token_num: int = 256
    image_patch_size: int = 16
    image_feature_dim: int = 1024
    image_proj_layer: str = None

    clip_model_name: bool = False

    model_type: str = 'pretrain'
    vocab_size: int = 16384
    max_batch_size: int = 512
    max_seq_len: int = 2048


#################################################################################
#                      Embedding Layers for Image Feature                       #
#################################################################################
# class PatchEmbedder(nn.Module):
#     def __init__(self, patch_size=16, in_channels=3, embed_dim=768):
#         super(PatchEmbedder, self).__init__()
#         self.patch_size = patch_size
#         self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

#     def forward(self, x):
#         # 输入x的形状应该是(B, C, H, W)，其中B是batch size，C是通道数，H和W是图像的高度和宽度
#         x = self.proj(x)  # 形状变为(B, embed_dim, num_patches ** 0.5, num_patches ** 0.5)
#         x = x.flatten(2)  # 将空间维度（高度和宽度）展平为单个维度，形状变为(B, embed_dim, num_patches)
#         x = x.transpose(1, 2)  # 变换维度顺序以匹配Transformer的输入要求，形状变为(B, num_patches, embed_dim)
#         return x


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=False)
        self.act = nn.GELU(approximate='tanh')
        self.fc2 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return x


#################################################################################
#                                  Llama Model                                    #
#################################################################################
class RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


class FeedForward(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        hidden_dim = 4 * config.dim
        hidden_dim = int(2 * hidden_dim / 3)
        # custom dim factor multiplier
        if config.ffn_dim_multiplier is not None:
            hidden_dim = int(config.ffn_dim_multiplier * hidden_dim)
        hidden_dim = find_multiple(hidden_dim, config.multiple_of)

        self.w1 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w3 = nn.Linear(config.dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, config.dim, bias=False)
        self.ffn_dropout = nn.Dropout(config.ffn_dropout_p)

    def forward(self, x):
        return self.ffn_dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))


class KVCache(nn.Module):
    def __init__(self, max_batch_size, max_seq_length, n_head, head_dim, dtype):
        super().__init__()
        cache_shape = (max_batch_size, n_head, max_seq_length, head_dim)
        self.register_buffer('k_cache', torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer('v_cache', torch.zeros(cache_shape, dtype=dtype))

    def update(self, input_pos, k_val, v_val):
        # input_pos: [S], k_val: [B, H, S, D]
        assert input_pos.shape[0] == k_val.shape[2]
        k_out = self.k_cache
        v_out = self.v_cache
        k_out[:, :, input_pos] = k_val
        v_out[:, :, input_pos] = v_val

        return k_out, v_out


class Attention(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        assert config.dim % config.n_head == 0
        self.dim = config.dim
        self.head_dim = config.dim // config.n_head
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head if config.n_kv_head is not None else config.n_head
        total_kv_dim = (self.n_head + 2 * self.n_kv_head) * self.head_dim

        # key, query, value projections for all heads, but in a batch
        self.wqkv = nn.Linear(config.dim, total_kv_dim, bias=False)
        self.wo = nn.Linear(config.dim, config.dim, bias=False)
        self.kv_cache = None

        # regularization
        self.attn_dropout_p = config.attn_dropout_p
        self.resid_dropout = nn.Dropout(config.resid_dropout_p)

    def forward(
        self, x: torch.Tensor, freqs_cis: torch.Tensor = None, 
        input_pos: Optional[torch.Tensor] = None, 
        mask: Optional[torch.Tensor] = None
    ):
        bsz, seqlen, _ = x.shape
        kv_size = self.n_kv_head * self.head_dim
        xq, xk, xv = self.wqkv(x).split([self.dim, kv_size, kv_size], dim=-1)

        xq = xq.view(bsz, seqlen, self.n_head, self.head_dim).contiguous()
        xk = xk.view(bsz, seqlen, self.n_kv_head, self.head_dim).contiguous()
        xv = xv.view(bsz, seqlen, self.n_kv_head, self.head_dim).contiguous()
        
        xq = apply_rotary_emb(xq, freqs_cis)
        xk = apply_rotary_emb(xk, freqs_cis)

        xq, xk, xv = map(lambda x: x.transpose(1, 2), (xq, xk, xv))

        if self.kv_cache is not None:
            keys, values = self.kv_cache.update(input_pos, xk, xv)
        else:
            keys, values = xk, xv
        keys = keys.repeat_interleave(self.n_head // self.n_kv_head, dim=1)
        values = values.repeat_interleave(self.n_head // self.n_kv_head, dim=1)

        output = F.scaled_dot_product_attention(
            xq, keys, values, 
            attn_mask=mask, 
            is_causal=True if mask is None else False, # is_causal=False is for KV cache
            dropout_p=self.attn_dropout_p if self.training else 0)            
        
        output = output.transpose(1, 2).contiguous().view(bsz, seqlen, self.dim).contiguous()

        output = self.resid_dropout(self.wo(output))
        return output


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelArgs, drop_path: float):
        super().__init__()
        self.attention = Attention(config)
        self.feed_forward = FeedForward(config)
        self.attention_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(
        self, x: torch.Tensor, freqs_cis: torch.Tensor, start_pos: int, mask: Optional[torch.Tensor] = None):
        h = x + self.drop_path(self.attention(self.attention_norm(x), freqs_cis, start_pos, mask))
        out = h + self.drop_path(self.feed_forward(self.ffn_norm(h)))
        return out


class Transformer(nn.Module):
    def __init__(self, config: ModelArgs):
        super().__init__()
        print('-------------------------config--------------------')
        print(config)
        self.config = config
        self.vocab_size = config.vocab_size
        self.n_layer = config.n_layer
        self.model_type = config.model_type

        self.text_token_num = config.text_token_num
        self.image_token_num = config.image_token_num
        self.cond_token_num = self.text_token_num + self.image_token_num + 2
        self.text_projection_layer = MLP(config.text_feature_dim, config.dim, config.dim)
        self.image_projection_layer = MLP(config.image_feature_dim, config.dim, config.dim)
                
        self.t2i_pad_embedding = nn.Parameter(torch.normal(mean=0.0, std=config.initializer_range, size=(1, 1, config.dim)))
        self.i2m_pad_embedding = nn.Parameter(torch.normal(mean=0.0, std=config.initializer_range, size=(1, 1, config.dim)))

        self.seg_token_embeddings = nn.Embedding(config.vocab_size, config.dim)

        # transformer blocks
        dpr = [x.item() for x in torch.linspace(0, config.drop_path_rate, config.n_layer)]
        self.layers = torch.nn.ModuleList()
        for layer_id in range(config.n_layer):
            self.layers.append(TransformerBlock(config, dpr[layer_id]))

        # output layer
        self.norm = RMSNorm(config.dim, eps=config.norm_eps)
        self.output = nn.Linear(config.dim, config.vocab_size, bias=False)

        # 1d rotary pos embedding
        self.freqs_cis = precompute_freqs_cis_1d_for_all_tokens(self.cond_token_num + self.image_token_num, self.config.dim // self.config.n_head, self.config.rope_base)
        
        # KVCache
        self.max_batch_size = -1
        self.max_seq_length = -1

        self.initialize_weights()

    def forward(
        self, 
        input_token_idx: torch.Tensor, 
        input_image_feature: torch.Tensor,
        input_text_feature: torch.Tensor,
        input_pos: Optional[torch.Tensor] = None, 
        targets: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        valid: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        bs = input_token_idx.shape[0] if input_token_idx is not None else input_image_feature.shape[0]
        if input_token_idx is not None and input_image_feature is not None: # training or naive inference
            token_embeddings = self.seg_token_embeddings(input_token_idx)
            i_m_embedding = self.i2m_pad_embedding.expand(bs, -1, -1)
            t_i_embedding = self.t2i_pad_embedding.expand(bs, -1, -1)
            image_embeddings = self.image_projection_layer(input_image_feature)
            text_embeddings = self.text_projection_layer(input_text_feature)

            h = torch.cat((text_embeddings, t_i_embedding,
                                            image_embeddings, i_m_embedding, token_embeddings), dim=1)
            assert h.shape[1] == mask.shape[-1], f"{h.shape}, {mask.shape}"
            # print('h', h.shape)
            # print('token_embeddings', token_embeddings.shape)
            # print('image_embeddings', image_embeddings.shape)
            # print('text_embeddings', text_embeddings.shape)
            # print('i_m_embedding', i_m_embedding.shape)

            self.freqs_cis = self.freqs_cis.to(h.device)
        else:
            if input_image_feature is not None: # prefill in inference
                i_m_embedding = self.i2m_pad_embedding.expand(bs, -1, -1)
                t_i_embedding = self.t2i_pad_embedding.expand(bs, -1, -1)
                image_embeddings = self.image_projection_layer(input_image_feature)
                text_embeddings = self.text_projection_layer(input_text_feature)
                h = torch.cat((text_embeddings, t_i_embedding,
                                                image_embeddings, i_m_embedding), dim=1)
            else:
                h = self.seg_token_embeddings(input_token_idx)

            bs = h.shape[0]
            mask = self.causal_mask[:bs, None, input_pos]
            self.freqs_cis = self.freqs_cis
        
        if self.training:
            freqs_cis = self.freqs_cis[:h.shape[1]]
        else:
            freqs_cis = self.freqs_cis[input_pos]

        # transformer blocks
        for layer in self.layers:
            h = layer(h, freqs_cis, input_pos, mask)
        
        # output layers
        h = self.norm(h)
        logits = self.output(h).float()
        
        if self.training:
            logits = logits[:, self.cond_token_num - 1:].contiguous()

        # if we are given some desired targets also calculate the loss
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).contiguous(), targets.view(-1).contiguous())

        return logits, loss


    def initialize_weights(self):        
        # Initialize nn.Linear and nn.Embedding
        self.apply(self._init_weights)

        # Zero-out output layers:
        nn.init.constant_(self.output.weight, 0)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def setup_caches(self, max_batch_size, max_seq_length, dtype):
        # if self.max_seq_length >= max_seq_length and self.max_batch_size >= max_batch_size:
        #     return
        head_dim = self.config.dim // self.config.n_head
        max_seq_length = find_multiple(max_seq_length, 8)
        self.max_seq_length = max_seq_length
        self.max_batch_size = max_batch_size
        for b in self.layers:
            b.attention.kv_cache = KVCache(max_batch_size, max_seq_length, self.config.n_head, head_dim, dtype)

        causal_mask = torch.tril(torch.ones(self.max_seq_length, self.max_seq_length, dtype=torch.bool))
        self.causal_mask = causal_mask.unsqueeze(0).repeat(self.max_batch_size, 1, 1)
        grid_size = int(self.image_token_num ** 0.5)
        assert grid_size * grid_size == self.image_token_num
        # self.freqs_cis = precompute_freqs_cis_2d(grid_size, self.config.dim // self.config.n_head, self.config.rope_base, self.cls_token_num)
        self.freqs_cis = precompute_freqs_cis_1d_for_all_tokens(self.cond_token_num + self.image_token_num, self.config.dim // self.config.n_head, self.config.rope_base)

    def get_fsdp_wrap_module_list(self) -> List[nn.Module]:
        return list(self.layers)



#################################################################################
#                      Rotary Positional Embedding Functions                    #
#################################################################################
# https://github.com/pytorch-labs/Llama-fast/blob/main/model.py 
# def precompute_freqs_cis(seq_len: int, n_elem: int, base: int = 10000, cls_token_num=120):
#     freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
#     t = torch.arange(seq_len, device=freqs.device)
#     freqs = torch.outer(t, freqs) # (seq_len, head_dim // 2)
#     freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
#     cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1) # (cls_token_num+seq_len, head_dim // 2, 2)
#     cond_cache = torch.cat([torch.zeros(cls_token_num, n_elem // 2, 2), cache]) # (cls_token_num+seq_len, head_dim // 2, 2)
#     return cond_cache 


# def precompute_freqs_cis_2d(grid_size: int, n_elem: int, base: int = 10000, cls_token_num=120):
#     # split the dimension into half, one for x and one for y
#     half_dim = n_elem // 2
#     freqs = 1.0 / (base ** (torch.arange(0, half_dim, 2)[: (half_dim // 2)].float() / half_dim))
#     t = torch.arange(grid_size, device=freqs.device)
#     freqs = torch.outer(t, freqs) # (grid_size, head_dim // 2)
#     freqs_grid = torch.concat([
#         freqs[:, None, :].expand(-1, grid_size, -1),
#         freqs[None, :, :].expand(grid_size, -1, -1),
#     ], dim=-1)  # (grid_size, grid_size, head_dim // 2)
#     cache_grid = torch.stack([torch.cos(freqs_grid), torch.sin(freqs_grid)], dim=-1) # (grid_size, grid_size, head_dim // 2, 2)
#     cache = cache_grid.flatten(0, 1)
#     cond_cache = torch.cat([torch.zeros(cls_token_num, n_elem // 2, 2), cache]) # (cls_token_num+grid_size**2, head_dim // 2, 2)
#     return cond_cache 


def precompute_freqs_cis_1d_for_all_tokens(seq_len: int, n_elem: int, base: int = 10000):
    freqs = 1.0 / (base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs) # (seq_len, head_dim // 2)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1) # (cls_token_num+seq_len, head_dim // 2, 2)
    # cond_cache = torch.cat([torch.zeros(cls_token_num, n_elem // 2, 2), cache]) # (cls_token_num+seq_len, head_dim // 2, 2)
    return cache 


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor):
    # x: (bs, seq_len, n_head, head_dim)
    # freqs_cis (seq_len, head_dim // 2, 2)
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2) # (bs, seq_len, n_head, head_dim//2, 2)
    freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2).contiguous() # (1, seq_len, 1, head_dim//2, 2)
    x_out2 = torch.stack([
            xshaped[..., 0] * freqs_cis[..., 0] - xshaped[..., 1] * freqs_cis[..., 1],
            xshaped[..., 1] * freqs_cis[..., 0] + xshaped[..., 0] * freqs_cis[..., 1],
    ], dim=-1)
    x_out2 = x_out2.flatten(3)
    return x_out2.type_as(x)



#################################################################################
#                                Llama Configs                                    #
#################################################################################
def Llama_7B(**kwargs):
    return Transformer(ModelArgs(n_layer=32, n_head=32, dim=4096, **kwargs)) # 6.6B

def Llama_3B(**kwargs):
    return Transformer(ModelArgs(n_layer=24, n_head=32, dim=3200, **kwargs)) # 3.1B

def Llama_H(**kwargs):
    return Transformer(ModelArgs(n_layer=22, n_head=32, dim=2304, **kwargs)) # 1.5B

def Llama_1B(**kwargs):
    return Transformer(ModelArgs(n_layer=22, n_head=32, dim=2048, **kwargs)) # 1.2B

def Llama_L(**kwargs):
    return Transformer(ModelArgs(n_layer=16, n_head=20, dim=1920, **kwargs)) # 0.77B

def Llama_B(**kwargs):
    return Transformer(ModelArgs(n_layer=14, n_head=16, dim=1376, **kwargs)) # 0.38B

# siglip dim 
# base 768
# large 1024
# gaint 1152
        
Llama_models = {
    'Llama_B': Llama_B, 'Llama_L': Llama_L, 'Llama_H': Llama_H, 
    'Llama_1B': Llama_1B, 'Llama_3B': Llama_3B, 'Llama_7B': Llama_7B
}

