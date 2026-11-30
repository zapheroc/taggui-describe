"""
`utils/clip_tokenizer.py`: the bundled CLIP ViT base patch32 tokenizer
behind the Stable Diffusion token counter (the app counts
`len(tokenizer(text).input_ids) - 2` — BOS + newline).

The expected token ids are fingerprinted against the bundled
`clip-vit-base-patch32/tokenizer.json` (a few of the ids are additionally
looked up in the file's vocabulary), so the test pins the Rust `tokenizers`
output to the bundled file.
"""
import json
from pathlib import Path

import pytest

from utils.clip_tokenizer import ClipTokenizer
from utils.utils import get_resource_path

TOKENIZER_DIR = get_resource_path(Path('clip-vit-base-patch32'))


@pytest.fixture(scope='module')
def tokenizer():
    return ClipTokenizer(TOKENIZER_DIR)


def test_empty_string_is_bos_and_eos(tokenizer):
    assert tokenizer('').input_ids == [49406, 49407]


def test_token_ids_for_plain_ascii(tokenizer):
    assert tokenizer('hello world').input_ids == [49406, 3306, 1002, 49407]
    assert tokenizer('cat and dog').input_ids == [49406, 2368, 537, 1929,
                                                  49407]


def test_token_ids_for_unicode(tokenizer):
    # CLIP's BPE splits non-Latin scripts into byte-level pieces.
    assert tokenizer('héllo wörld 🐱').input_ids == \
        [49406, 71, 3459, 19293, 86, 31762, 730, 22979, 49407]


def test_tokenization_is_deterministic(tokenizer):
    text = 'a cat sitting on a mat'
    assert tokenizer(text).input_ids == tokenizer(text).input_ids


def test_the_app_convention_subtracts_two_tokens(tokenizer):
    # `len(input_ids) - 2` (BOS + the newline token the SD pipeline adds)
    # must stay non-negative for the inputs the counter sees.
    for text in ('', 'cat', 'a very long tag ' * 200):
        assert len(tokenizer(text).input_ids) - 2 >= 0


def test_fingerprint_matches_the_bundled_vocabulary():
    # Cross-check the fingerprint ids against the vocabulary of the
    # bundled tokenizer.json, so a stale constant cannot silently pass.
    # (CLIP's BPE vocab keys carry a `</w>` word-ending suffix on word
    # tokens, which the pre-tokenizer appends before merging.)
    data = json.loads((TOKENIZER_DIR / 'tokenizer.json').read_text())
    vocab = data['model']['vocab']
    assert vocab['hello</w>'] == 3306
    assert vocab['world</w>'] == 1002
    assert vocab['cat</w>'] == 2368
    assert vocab['and</w>'] == 537
    assert vocab['dog</w>'] == 1929
