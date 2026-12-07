"""
`models/similarity.py`: the 256-bit pHash core of the Find Duplicates
dialog's Near Duplicates mode. The hex/hex, Hamming, neighbor and grouping
functions are pure logic and are tested directly; the image hashing
functions are tested against small real images.
"""
from pathlib import Path

import numpy as np
import pytest
from PIL import Image as PilImage

from models import similarity
from models.similarity import (ScanCancelled, TooManyMatches,
                               compute_neighbors, compute_phash,
                               compute_phash_mirrored, hashes_to_bytes,
                               hamming_distance, phash_from_hex,
                               phash_to_hex, seed_group)

from tests.helpers import make_image, make_duplicate

PHASH_BITS = similarity.PHASH_BITS
assert PHASH_BITS == 256


def _bits(value: int, n: int) -> int:
    mask = (1 << n) - 1
    return value & mask


# --- pHash of real images ----------------------------------------------

def test_phash_is_deterministic(tmp_path):
    path = make_image(tmp_path / 'a.png', random=True)
    assert compute_phash(path) == compute_phash(path)


def test_phash_is_256_bits(tmp_path):
    path = make_image(tmp_path / 'a.png', random=True)
    value = compute_phash(path)
    assert value is not None
    assert 0 <= value < (1 << PHASH_BITS)


def test_phash_returns_none_for_unreadable_file(tmp_path):
    bad = tmp_path / 'bad.png'
    bad.write_bytes(b'this is not an image')
    assert compute_phash(bad) is None
    assert compute_phash(tmp_path / 'missing.png') is None


def test_phash_mirrored_of_flipped_image_equals_direct(tmp_path):
    # A smooth, left-right asymmetric image: flipping it must make
    # `compute_phash_mirrored` of the flipped file equal the direct pHash
    # of the original (they hash the same pixels).
    width, height = 128, 64
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)
    array = np.stack([np.tile(x[None, :], (height, 1)),
                      np.tile(y[:, None], (1, width)),
                      np.full((height, width), 128, np.uint8)], axis=-1)
    original = tmp_path / 'original.png'
    PilImage.fromarray(array, 'RGB').save(original)
    flipped = tmp_path / 'flipped.png'
    PilImage.fromarray(array[:, ::-1], 'RGB').save(flipped)

    assert compute_phash_mirrored(flipped) == compute_phash(original)
    # Sanity: the direct hashes of the two files differ (asymmetry is real),
    # so the equality above is meaningful.
    assert compute_phash(original) != compute_phash(flipped)


def test_phash_is_stable_under_scaling(tmp_path):
    # A smooth geometric pattern: the 256-bit pHash of the 2x-scaled copy
    # must be very close to the original's (pHash is a *perceptual* hash).
    # (A full-frame linear gradient is deliberately avoided: its DCT has
    # many significant mid-frequency coefficients, so resampling shifts the
    # hash — a ramp is a pathological pHash input, not a realistic image.)
    from PIL import ImageDraw

    width, height = 128, 96
    image = PilImage.new('RGB', (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    draw.ellipse([10, 10, 90, 80], fill=(200, 30, 30))
    draw.rectangle([70, 40, 120, 90], fill=(30, 30, 200))
    original = tmp_path / 'original.png'
    image.save(original)
    scaled = tmp_path / 'scaled.png'
    PilImage.open(original).resize((width * 2, height * 2),
                                   PilImage.BICUBIC).save(scaled)

    distance = hamming_distance(compute_phash(original),
                                compute_phash(scaled))
    assert distance <= 16


def test_phash_differs_for_different_content(tmp_path):
    # Two clearly different images must have hashes far apart, so the
    # threshold-based grouping has something to separate.
    from PIL import ImageDraw

    def _pattern(path, shape):
        image = PilImage.new('RGB', (128, 96), (240, 240, 240))
        draw = ImageDraw.Draw(image)
        if shape == 'circle':
            draw.ellipse([10, 10, 90, 80], fill=(200, 30, 30))
        else:
            draw.rectangle([10, 10, 118, 86], fill=(30, 30, 200))
        image.save(path)

    circle = tmp_path / 'circle.png'
    rect = tmp_path / 'rect.png'
    _pattern(circle, 'circle')
    _pattern(rect, 'rect')
    assert hamming_distance(compute_phash(circle), compute_phash(rect)) > 32


def test_phash_pixel_limit_raised_once_and_not_restored(monkeypatch):
    # Regression (n4): `Image.MAX_IMAGE_PIXELS` is a process global; the
    # old per-call read-modify-restore in `_load_for_phash` interleaved
    # across the pHash worker pool and could leave the global at the
    # raised value forever. The new contract: raised once, never restored
    # (the race itself is not deterministically reproducible — this pins
    # the contract).
    import PIL.Image as pil_image
    from models import similarity
    monkeypatch.setattr(similarity, '_phash_limit_raised', False)
    monkeypatch.setattr(pil_image, 'MAX_IMAGE_PIXELS', None)
    similarity._raise_phash_pixel_limit()
    assert pil_image.MAX_IMAGE_PIXELS == similarity._MAX_PHASH_PIXELS
    # A second call is a no-op: it must NOT re-raise or restore a global
    # that changed in the meantime.
    pil_image.MAX_IMAGE_PIXELS = 123
    similarity._raise_phash_pixel_limit()
    assert pil_image.MAX_IMAGE_PIXELS == 123


# --- hex / byte round trips ----------------------------------------------

def test_hex_round_trip():
    value = int.from_bytes(np.random.default_rng(42).bytes(32), 'big')
    hex_text = phash_to_hex(value)
    assert len(hex_text) == 64
    assert phash_from_hex(hex_text) == value


def test_hashes_to_bytes_round_trip():
    rng = np.random.default_rng(7)
    values = [int.from_bytes(rng.bytes(32), 'big') for _ in range(5)]
    matrix = hashes_to_bytes(values)
    assert matrix.shape == (5, 32)
    assert matrix.dtype == np.uint8
    for value, row in zip(values, matrix):
        assert row.tobytes() == value.to_bytes(32, 'big')


def test_hashes_to_bytes_empty():
    assert hashes_to_bytes([]).shape == (0, 32)


# --- Hamming distance ------------------------------------------------------

def test_hamming_distance_known_values():
    assert hamming_distance(0, 0) == 0
    assert hamming_distance(1, 0) == 1
    assert hamming_distance(0xFF, 0) == 8
    assert hamming_distance((1 << 256) - 1, 0) == 256
    a = int.from_bytes(bytes(range(32)), 'big')
    b = int.from_bytes(bytes(range(16, 48)), 'big')
    assert hamming_distance(a, b) == hamming_distance(b, a)


# --- compute_neighbors ------------------------------------------------------

def _hash_with_bits(*bit_positions) -> int:
    value = 0
    for position in bit_positions:
        value |= 1 << position
    return value


def test_neighbors_within_threshold():
    h0 = 0
    h1 = _hash_with_bits(0)            # distance 1 from h0
    h2 = (1 << 256) - 1                # distance 256 from h0
    neighbors = compute_neighbors([h0, h1, h2], threshold=1,
                                  worker_count=1)
    assert neighbors[0] == [(1, 1, False)]
    assert neighbors[1] == [(0, 1, False)]
    assert neighbors[2] == []


def test_neighbors_threshold_is_inclusive():
    h0 = 0
    h1 = _hash_with_bits(0, 1)         # distance exactly 2
    neighbors = compute_neighbors([h0, h1], threshold=2, worker_count=1)
    assert neighbors[0] == [(1, 2, False)]
    neighbors = compute_neighbors([h0, h1], threshold=1, worker_count=1)
    assert neighbors[0] == []


def test_neighbors_exclude_self():
    neighbors = compute_neighbors([0, 0], threshold=256, worker_count=1)
    assert neighbors[0] == [(1, 0, False)]
    assert neighbors[1] == [(0, 0, False)]


def test_self_pair_excluded_above_bit_threshold():
    # Regression (n3): the self pair is excluded by a `PHASH_BITS + 1`
    # sentinel distance, which stops working for a threshold above
    # `PHASH_BITS` (the threshold is clamped to it). Two identical hashes:
    # each image is within any threshold of the other (distance 0), but
    # never of itself.
    neighbors = compute_neighbors([0, 0], threshold=1000, worker_count=1)
    assert neighbors == [[(1, 0, False)], [(0, 0, False)]]


def test_neighbors_mirror_distance_is_used_when_smaller():
    # Pair (0, 1): direct distance 10, mirrored distance 2. The link for
    # 0 -> 1 must carry the mirrored distance and flag; the reverse link
    # (1 -> 0) compares h1 with the mirror of h0 (distance 10) and stays
    # direct — the pair distance is not symmetric.
    direct = _hash_with_bits(0, 1, 2, 3, 4, 5, 6, 7, 8, 9)   # 10 bits
    mirror_of_1 = _hash_with_bits(255, 254)                  # 2 bits
    neighbors = compute_neighbors([0, direct],
                                  mirrored_hashes=[0, mirror_of_1],
                                  threshold=20, worker_count=1)
    assert neighbors[0] == [(1, 2, True)]
    assert neighbors[1] == [(0, 10, False)]


def test_neighbors_cancelled():
    hashes = [0] * 400  # more than one distance chunk
    with pytest.raises(ScanCancelled):
        compute_neighbors(hashes, threshold=1, worker_count=1,
                          should_cancel=lambda: True)


def test_neighbors_too_many_matches():
    # Ten identical hashes: 90 links, over the cap of 50.
    with pytest.raises(TooManyMatches):
        compute_neighbors([0] * 10, threshold=1, worker_count=1,
                          max_pairs=50)


def test_check_pair_cap_raises_on_the_exceeding_increment():
    # Regression (m11): the cap is enforced per stored link, so the raise
    # fires the moment the total first passes `max_pairs` — not per
    # `_DISTANCE_CHUNK` rows, where a whole chunk could overshoot the cap
    # by ~0.5 GB of links before firing.
    import threading
    pair_count = [0]
    lock = threading.Lock()
    for _ in range(3):
        similarity._check_pair_cap(pair_count, lock, 3)  # 1..3: no raise
    assert pair_count[0] == 3
    with pytest.raises(TooManyMatches):
        similarity._check_pair_cap(pair_count, lock, 3)  # the 4th: raise


def test_neighbors_pair_cap_is_checked_per_link(monkeypatch):
    # Smoke through the real path with a tiny chunk: 4 identical hashes at
    # threshold 0 form 12 links in 2 chunks of 2 rows. The cap of 3 fires
    # mid-first-chunk (the per-link call site is exercised on the real
    # path), and with no cap the full 12-link result is still correct (the
    # per-link guard does not disturb the normal pass).
    monkeypatch.setattr(similarity, '_DISTANCE_CHUNK', 2)
    with pytest.raises(TooManyMatches):
        compute_neighbors([0] * 4, threshold=0, worker_count=1,
                          max_pairs=3)
    neighbors = compute_neighbors([0] * 4, threshold=0, worker_count=1)
    assert sum(len(row) for row in neighbors) == 12
    for i, row in enumerate(neighbors):
        assert row == [(j, 0, False) for j in range(4) if j != i]


def test_neighbors_threaded_matches_serial():
    rng = np.random.default_rng(1234)
    hashes = [int.from_bytes(rng.bytes(32), 'big') for _ in range(500)]
    serial = compute_neighbors(hashes, threshold=8, worker_count=1)
    threaded = compute_neighbors(hashes, threshold=8, worker_count=8)
    assert threaded == serial


# --- seed_group --------------------------------------------------------------

def test_seed_group_non_transitive():
    # A~B, B~C, but A not~C. With A forced to be the first seed (it has the
    # best order key), B joins A's group and C — which only meets the
    # threshold with B, not with the representative A — cannot: it ends up
    # in its own 1-image group (which the caller may drop).
    neighbors = [[(1, 1, False)],
                 [(0, 1, False), (2, 1, False)],
                 []]
    order_keys = [(3, 0, 0, 'a'), (2, 0, 0, 'b'), (1, 0, 0, 'c')]
    groups = seed_group(neighbors, order_keys)
    assert groups == [(0, [0, 1]), (2, [2])]


def test_seed_group_one_directional_link():
    # The link exists only in the 1 -> 0 direction (a mirrored pair). Both
    # are seed candidates; with 1 seeded first it claims 0.
    neighbors = [[], [(0, 1, True)]]
    order_keys = [(1, 0, 0, 'a'), (1, 0, 0, 'b')]
    groups = seed_group(neighbors, order_keys)
    assert groups == [(1, [1, 0])]


def test_seed_group_order_keys_decide_seed_order():
    # Two independent pairs; the pair with the better (larger) order key
    # seeds first. (Keys compare lexicographically, so the path is the
    # final tie-breaker: 'd' > 'c'.)
    neighbors = [[(1, 1, False)], [(0, 1, False)],
                 [(3, 1, False)], [(2, 1, False)]]
    order_keys = [(1, 0, 0, 'a'), (1, 0, 0, 'b'),
                  (2, 0, 0, 'd'), (2, 0, 0, 'c')]
    groups = seed_group(neighbors, order_keys)
    assert [seed for seed, _ in groups] == [2, 1]
    assert groups[0][1] == [2, 3]
    assert groups[1][1] == [1, 0]


def test_seed_group_member_order():
    # Members follow the seed: first the images the seed links to (in its
    # neighbor-list order), then the images that link only to the seed (in
    # index order).
    neighbors = [[(1, 1, False), (3, 1, False)],
                 [(0, 1, False)],
                 [(0, 1, True)],
                 [(0, 1, False)]]
    order_keys = [(3, 0, 0, 'a'), (1, 0, 0, 'b'), (1, 0, 0, 'c'),
                  (1, 0, 0, 'd')]
    groups = seed_group(neighbors, order_keys)
    assert groups == [(0, [0, 1, 3, 2])]


def test_seed_group_isolated_image_forms_no_group():
    # An image with no link in either direction is never a seed, even
    # when it has a better order key.
    neighbors = [[], [(2, 1, False)], [(1, 1, False)]]
    order_keys = [(5, 0, 0, 'a'), (1, 0, 0, 'b'), (1, 0, 0, 'c')]
    groups = seed_group(neighbors, order_keys)
    assert [seed for seed, _ in groups] == [2]
    assert groups[0][1] == [2, 1]


def test_seed_group_empty():
    assert seed_group([], []) == []
    assert seed_group([[], []], [(0,), (0,)]) == []
