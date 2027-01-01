"""Build the public checkpoint inside the Harbor image, never on the exporter host."""

import copy
import hashlib
import json
import sys
from pathlib import Path

if __package__:
    from .disguise import disguise_model, verify_disguise_equivalence
else:
    from disguise import disguise_model, verify_disguise_equivalence


def prepare(model_id, revision, seed):
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    torch.set_num_threads(2)
    tokenizer = GPT2TokenizerFast.from_pretrained(model_id, revision=revision)
    original = GPT2LMHeadModel.from_pretrained(model_id, revision=revision, use_safetensors=True,
                                             attn_implementation='eager').float().eval()
    model = disguise_model(copy.deepcopy(original), int(seed))
    difference = verify_disguise_equivalence(original, model, tokenizer)
    return model, tokenizer, difference


def save_model(model, tokenizer, destination):
    model.save_pretrained(destination, safe_serialization=True, max_shard_size='2GB')
    tokenizer.save_pretrained(destination)
    hashes = {}
    for path in sorted(destination.rglob('*')):
        if path.is_file():
            with path.open('rb') as handle:
                hashes[str(path.relative_to(destination.parent))] = hashlib.file_digest(handle, 'sha256').hexdigest()
    if not {'model/model.safetensors', 'model/config.json', 'model/tokenizer.json'} <= hashes.keys():
        raise ValueError('incomplete checkpoint')
    return hashes


def build(model_id, revision, seed, destination):
    model, tokenizer, difference = prepare(model_id, revision, seed)
    print(f'maximum logit difference: {difference:.8g}')
    hashes = save_model(model, tokenizer, destination)
    Path('/opt/model-sha256.json').write_text(json.dumps(hashes))


if __name__ == '__main__':
    build(*sys.argv[1:4], Path(sys.argv[4]))
