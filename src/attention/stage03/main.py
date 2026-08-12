import torch
import torch.nn as nn


inputs = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your
        [0.55, 0.87, 0.66],  # journey
        [0.57, 0.85, 0.64],  # starts
        [0.22, 0.58, 0.33],  # with
        [0.77, 0.25, 0.10],  # one
        [0.05, 0.80, 0.55],  # step
    ]
)


class SelfAttention_v2(nn.Module):
    def __init__(self, d_in, d_out, qkv_bias=False):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)

    def forward(self, x):
        query = self.W_query(x)
        key = self.W_key(x)
        value = self.W_value(x)

        attn_scores = query @ key.T
        attn_weights = torch.softmax(attn_scores / (key.shape[-1] ** 0.5), dim=-1)
        context_vec = attn_weights @ value

        return context_vec

torch.manual_seed(789)
sa_v2 = SelfAttention_v2(d_in=inputs.shape[1], d_out=2)

queries = sa_v2.W_query(inputs)
keys = sa_v2.W_key(inputs)
values = sa_v2.W_value(inputs)
attn_scores = queries @ keys.T
attn_weights = torch.softmax(attn_scores / (keys.shape[-1] ** 0.5), dim=-1)
# print("Attention weights:", attn_weights)

context_length = attn_scores.shape[0]
# mask_simple = torch.tril(torch.ones(context_length, context_length))
# print("Mask (simple):", mask_simple)

# masked_simple = attn_weights * mask_simple
# print("Masked (simple):", masked_simple)

# row_sums = masked_simple.sum(dim=1, keepdim=True)
# masked_simple_norm = masked_simple / row_sums
# print("Masked (simple) normalized:", masked_simple_norm)


mask = torch.triu(torch.ones(context_length, context_length), diagonal=1)
masked = attn_scores.masked_fill(mask.bool(), -torch.inf)
# print("Masked (with -inf):", masked)

attn_weights = torch.softmax(masked / (keys.shape[-1] ** 0.5), dim=-1)
# print(attn_weights)

# context_vec = attn_weights @ values
# print("Context vector:", context_vec)


torch.manual_seed(123)

dropout = nn.Dropout(p=0.5)
example = torch.ones(6, 6)
# print(dropout(example))


torch.manual_seed(123)
print(dropout(attn_weights))
