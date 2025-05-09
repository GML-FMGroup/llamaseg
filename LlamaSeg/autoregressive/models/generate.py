# Modified from:
#   gpt-fast: https://github.com/pytorch-labs/gpt-fast/blob/main/generate.py
#   DiT:      https://github.com/facebookresearch/DiT/blob/main/models.py
import torch
import torch.nn as nn
from torch.nn import functional as F
import torch._dynamo.config
import torch._inductor.config
import copy
# torch._inductor.config.coordinate_descent_tuning = True
# torch._inductor.config.triton.unique_kernel_names = True
# torch._inductor.config.fx_graph_cache = True # Experimental feature to reduce compilation times, will be on by default in future



def sample(logits, policy):
    # print('sample(logits)', logits.shape)
    # logits = logits[:, -1, :] / max(temperature, 1e-5)
    logits = logits[:, -1, :]
    probs = F.softmax(logits, dim=-1)
    if policy == 'greedy':
        _, idx = torch.topk(probs, k=1, dim=-1)
    else:
        idx = torch.multinomial(probs, num_samples=1)
    return idx


def prefill(model, input_image_feature: torch.Tensor, input_text_feature: torch.Tensor, input_pos: torch.Tensor, policy: str = 'greedy'):
    logits, _ = model(input_token_idx=None, input_image_feature=input_image_feature, input_text_feature=input_text_feature, input_pos=input_pos)
    return sample(logits, policy), logits[:, -1:]


def decode_one_token(model, x: torch.Tensor, input_pos: torch.Tensor, policy: str = 'greedy'):
    assert input_pos.shape[-1] == 1
    logits, _ = model(input_token_idx=x, input_image_feature=None, input_text_feature=None, input_pos=input_pos)
    # print('decode_one_token(logits)', logits.shape)
    return sample(logits, policy), logits


def decode_n_tokens(model, cur_token: torch.Tensor, input_pos: torch.Tensor, num_new_tokens: int, policy: str = 'greedy'):
    new_tokens, new_probs = [], []
    for i in range(num_new_tokens):
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True): # Actually better for Inductor to codegen attention here
            next_token, next_prob = decode_one_token(model, cur_token, input_pos)
            input_pos += 1
            new_tokens.append(next_token.clone())
            new_probs.append(next_prob.clone())
            cur_token = next_token.view(-1, 1)
    
    return new_tokens, new_probs


@torch.no_grad()
def generate(model, input_image_feature, input_text_feature, emb_masks, max_new_tokens, dim=16384, policy='greedy'):
    T_text = input_text_feature.shape[1]
    T_image = input_image_feature.shape[1]
    T = T_text + T_image + 2
    T_new = T + max_new_tokens
    max_seq_length = T_new
    max_batch_size = input_image_feature.shape[0]

    device = input_image_feature.device
    with torch.device(device):
        model.setup_caches(max_batch_size=max_batch_size, max_seq_length=max_seq_length, dtype=input_text_feature.dtype)
    
    if emb_masks is not None:
        assert emb_masks.shape[0] == max_batch_size, f"{emb_masks.shape[0]}, {max_batch_size}"
        assert emb_masks.shape[-1] == T, f"{emb_masks.shape[-1]}, {T}"

        model.causal_mask[:, :, :T] = model.causal_mask[:, :, :T] * emb_masks.unsqueeze(1)

        eye_matrix = torch.eye(model.causal_mask.size(1), model.causal_mask.size(2), device=device)
        model.causal_mask[:] = model.causal_mask * (1 - eye_matrix) + eye_matrix

    
    # create an empty tensor of the expected final shape and fill in the current tokens
    token_seq = torch.empty((max_batch_size, T_new), dtype=torch.int, device=device)
    logits = torch.empty((max_batch_size, T_new, dim), dtype=input_text_feature.dtype, device=device)

    input_pos = torch.arange(0, T, device=device)
    next_token, logit = prefill(model, input_image_feature, input_text_feature, input_pos, policy=policy)
    token_seq[:, T:T+1] = next_token
    logits[:, T:T+1] = logit

    input_pos = torch.tensor([T], device=device, dtype=torch.int)
    generated_tokens, new_logits = decode_n_tokens(model, next_token, input_pos, max_new_tokens-1, policy=policy)
    token_seq[:, T+1:] = torch.cat(generated_tokens, dim=1)
    logits[:, T+1:] = torch.cat(new_logits, dim=1)

    return token_seq[:, T:], logits[:, T:]
