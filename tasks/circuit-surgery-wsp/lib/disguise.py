"""Change GPT-2's internal bases without changing its residual stream."""

import math


def conjugate(query, key, value, output, query_basis, value_basis):
    """Inputs have a leading head axis; Q/K/V include a final bias row."""
    query_map, query_inverse = query_basis
    value_map, value_inverse = value_basis
    return (
        query @ query_map,
        key @ query_inverse.swapaxes(-2, -1),
        value @ value_map,
        value_inverse @ output,
    )


def _basis(heads, width, generator):
    import torch

    options = dict(dtype=torch.float64, generator=generator)
    orthogonal, triangular = torch.linalg.qr(torch.randn(2, heads, width, width, **options))
    left, right = orthogonal * triangular.diagonal(dim1=-2, dim2=-1).sign().unsqueeze(-2)
    scales = ((2 * torch.rand(heads, 1, width, **options) - 1) * math.log(2)).exp()
    return (left * scales) @ right.mT, (right / scales) @ left.mT


def disguise_model(model, seed):
    """Disguise a float32 CPU checkpoint in place, using only a local RNG."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    heads = model.config.n_head
    size = model.config.n_embd
    width = size // heads
    with torch.no_grad():
        for block in model.transformer.h:
            attention = block.attn
            packed = attention.c_attn
            if packed.weight.device.type != 'cpu' or packed.weight.dtype != torch.float32:
                raise ValueError('expected a float32 CPU model')
            order = torch.randperm(heads, generator=generator)
            augmented = torch.cat((packed.weight, packed.bias[None]), dim=0)
            query, key, value = augmented.view(size + 1, 3, heads, width).permute(1, 2, 0, 3).index_select(1, order).double()
            output = attention.c_proj.weight.view(heads, width, size)[order].double()
            query, key, value, output = conjugate(
                query, key, value, output,
                _basis(heads, width, generator), _basis(heads, width, generator),
            )
            new_packed = torch.stack((query, key, value)).permute(2, 0, 1, 3).reshape(size + 1, 3 * size)
            packed.weight.copy_(new_packed[:-1])
            packed.bias.copy_(new_packed[-1])
            attention.c_proj.weight.copy_(output.reshape(size, size))

            mlp = block.mlp
            neurons = torch.randperm(mlp.c_fc.bias.numel(), generator=generator)
            mlp.c_fc.weight.copy_(mlp.c_fc.weight.index_select(1, neurons))
            mlp.c_fc.bias.copy_(mlp.c_fc.bias.index_select(0, neurons))
            mlp.c_proj.weight.copy_(mlp.c_proj.weight.index_select(0, neurons))
    return model


def verify_disguise_equivalence(orig_model, disg_model, tokenizer):
    import torch

    prompts = (
        'At noon the ferryman tied his boat to the pier.',
        'When two friends went shopping, one gave a book to',
        'The exhibition ran from the year 1642 to the year 16',
    )
    orig_model.eval()
    disg_model.eval()
    maximum = 0.0
    with torch.inference_mode():
        for text in prompts:
            inputs = tokenizer(text, return_tensors='pt')
            before = orig_model(**inputs, use_cache=False).logits
            after = disg_model(**inputs, use_cache=False).logits
            difference = (before - after).abs().max().item()
            if not difference < 5e-4:
                raise ValueError(f'disguise changed logits by {difference:.8g}')
            maximum = max(maximum, difference)
    return maximum
