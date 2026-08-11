"""Compute a context vector with a minimal attention example."""

import torch


INPUTS = torch.tensor(
    [
        [0.43, 0.15, 0.89],  # Your
        [0.55, 0.87, 0.66],  # journey
        [0.57, 0.85, 0.64],  # starts
        [0.22, 0.58, 0.33],  # with
        [0.77, 0.25, 0.10],  # one
        [0.05, 0.80, 0.55],  # step
    ]
)


def compute_context_vector(
    inputs: torch.Tensor,
    query_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return attention weights and the context vector for one input token."""
    query = inputs[query_index]
    attention_scores = inputs @ query
    attention_weights = torch.softmax(attention_scores, dim=0)
    context_vector = attention_weights @ inputs
    return attention_weights, context_vector


def main() -> None:
    attention_weights, context_vector = compute_context_vector(INPUTS, query_index=1)
    print("Attention weights:", attention_weights)
    print("Weights sum:", attention_weights.sum())
    print("Context vector:", context_vector)


if __name__ == "__main__":
    main()
