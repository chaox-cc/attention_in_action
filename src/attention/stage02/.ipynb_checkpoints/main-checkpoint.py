"""Compute a context vector with a minimal attention example."""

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

x_2 = inputs[1]
d_in = inputs.shape[1]
d_out = 2

torch.manual_seed(123)

W_query = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_key   = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)
W_value = torch.nn.Parameter(torch.rand(d_in, d_out), requires_grad=False)

# token 2
query_2 = x_2 @ W_query
key_2 = x_2 @ W_key
value_2 = x_2 @ W_value

# 所有token的向量
keys = inputs @ W_key
values = inputs @ W_value

attn_scores_2 = query_2 @ keys.T
d_k = keys.shape[-1]
attn_weights_2 = torch.softmax(attn_scores_2 / d_k**0.5, dim=-1)

context_vec_2 = attn_weights_2 @ values

print("Context vector:", context_vec_2)

torch.manual_seed(123)

class SelfAttention_v1(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.W_query = nn.Parameter(torch.rand(d_in, d_out))
        self.W_key = nn.Parameter(torch.rand(d_in, d_out))
        self.W_value = nn.Parameter(torch.rand(d_in, d_out))

    def forward(self, x):
        query = x @ self.W_query
        key = x @ self.W_key
        value = x @ self.W_value

        attn_scores = query @ key.T
        attn_weights = torch.softmax(attn_scores / (key.shape[-1] ** 0.5), dim=-1)
        context_vec = attn_weights @ value

        return context_vec

# sa_v1 = SelfAttention_v1(d_in, d_out)
# print("Context vector:", sa_v1(inputs))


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
sa_v2 = SelfAttention_v2(d_in, d_out)

torch.manual_seed(789)
sa_v1 = SelfAttention_v1(d_in, d_out)

print(sa_v1(inputs))
print(sa_v2(inputs))