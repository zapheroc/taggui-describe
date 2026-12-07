"""
Perceptual similarity of the loaded images (the Find Duplicates dialog's
Near Duplicates mode): 256-bit pHash computation, vectorized Hamming
distances, and seed-based (non-transitive) grouping.

Imported only by the Find Duplicates dialog, which the main window
imports lazily when the dialog is opened, so the heavy dependencies are
never loaded at application start: `numpy` is imported at module level here
(moderate cost, paid once on dialog open) and `imagehash`/`scipy` are
imported inside `_load_for_phash` (paid on the first scan, in the worker
thread).

The 256-bit hashes are stored in the database as 64-character hex strings
(the `phash` table, schema version 4 — a 256-bit value does not fit in a
SQLite `INTEGER`) and compared here as 32 bytes through a lookup-table
Hamming distance: numpy has no popcount ufunc, so the distance of two bytes
is `_HAMMING_LUT[x ^ y]`, accumulated over the 32 bytes of a hash. The
LUT/`XOR`/accumulate loop releases the GIL on the numpy calls, so a
`ThreadPoolExecutor` parallelizes it across cores (measured ~10x with 16
workers on this machine).
"""

import threading
from pathlib import Path

import numpy as np

# The pHash parameters, in one place so the stored `phash_version` always
# matches the computation: imagehash 4.x `phash` with `hash_size=16`
# (16x16 bits = 256 bits); the image is exif-transposed, its alpha channel
# composited over white, converted to RGB, and (for JPEG) decoded at most
# 128x128 via `draft`; the first frame of an animated image.
PHASH_BITS = 256
PHASH_BYTES = PHASH_BITS // 8
PHASH_VERSION = 1

# How far to decode JPEGs for the hash (the `draft` size hint).
_JPEG_DRAFT_SIZE = (128, 128)

# A generous upper bound for decompression-bomb protection, raised for the
# scan only (it runs in worker threads); legitimate huge images (e.g.
# 200MP scans) must still be hashable.
_MAX_PHASH_PIXELS = 400_000_000

# The raised `Image.MAX_IMAGE_PIXELS` is set once for the process lifetime
# and never restored: the pHash worker pool decodes up to 16 images at
# once, and the old per-call read-modify-restore interleaved across those
# threads could leave the process global at the raised value (a thread
# that captured the limit another thread had ALREADY raised restores that
# raised value on exit). Raising it permanently is harmless: it only
# loosens PIL's decompression-bomb guard for the rest of the process, and
# to exactly the value the pHash pass needs.
_phash_limit_raised = False


def _raise_phash_pixel_limit() -> None:
    """Raise `Image.MAX_IMAGE_PIXELS` to at least `_MAX_PHASH_PIXELS`,
    once (the flag makes repeated calls no-ops). The raise is monotonic
    (a thread only ever writes the same target or skips), so concurrent
    first calls need no lock: the global ends at the target either way."""
    global _phash_limit_raised
    if _phash_limit_raised:
        return
    _phash_limit_raised = True
    from PIL import Image
    if (Image.MAX_IMAGE_PIXELS is None
            or Image.MAX_IMAGE_PIXELS < _MAX_PHASH_PIXELS):
        Image.MAX_IMAGE_PIXELS = _MAX_PHASH_PIXELS

# Row chunk of the distance pass. With `worker_count` chunks in flight at
# once, the in-flight distance memory is ~5*chunk*N bytes (the uint16
# result matrix plus a uint8 XOR and a uint16 LUT temporary per byte
# column): at the default 16 workers that is ~0.5 GiB for N=50k with
# chunk=128 (vs ~2 GiB for chunk=512), for the same total work.
_DISTANCE_CHUNK = 128

# Popcount of every possible byte value, for the lookup-table Hamming
# distance.
_HAMMING_LUT = np.array([bin(i).count('1') for i in range(256)],
                        dtype=np.uint16)


class ScanCancelled(Exception):
    """Raised by `compute_neighbors` when the scan is cancelled."""


class TooManyMatches(Exception):
    """Raised by `compute_neighbors` when more than `max_pairs` neighbor
    links would be stored (a threshold so broad that nearly everything
    matches everything). The caller should lower the threshold."""


def _check_pair_cap(pair_count: list, pair_count_lock: threading.Lock,
                    max_pairs: int) -> None:
    """
    Increment the shared stored-link count by one and raise
    `TooManyMatches` once it passes `max_pairs`. Called once per stored
    neighbor link from `compute_neighbors`' distance pass, so the cap is
    enforced per link instead of per `_DISTANCE_CHUNK` rows (a whole chunk
    could otherwise overshoot the cap by ~0.5 GB of links before firing).
    """
    with pair_count_lock:
        pair_count[0] += 1
        if pair_count[0] > max_pairs:
            raise TooManyMatches()


def _load_for_phash(image_path: Path, mirrored: bool):
    """
    The image at `image_path`, prepared for pHash (EXIF orientation
    honored, first frame, alpha over white, RGB, JPEGs at most
    128x128), or None when it cannot be read.

    Left-right mirrored when `mirrored` (the optional mirror matching).
    The returned image is left open: the caller hashes it and closes it.
    """
    from PIL import Image, ImageOps

    _raise_phash_pixel_limit()
    try:
        with Image.open(image_path) as image:
            # The first frame of an animated image.
            image.seek(0)
            # Honor the EXIF orientation (the same treatment as the
            # thumbnail and captioning load paths). When no orientation is
            # stored this returns the image itself, without loading it.
            image = ImageOps.exif_transpose(image)
            if image is not None and image.format == 'JPEG':
                # Decode at a reduced size (a no-op if the image was
                # already loaded, e.g. by a real orientation transpose).
                image.draft('RGB', _JPEG_DRAFT_SIZE)
            if mirrored:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
            if image.mode in ('RGBA', 'LA', 'PA') or (
                    image.mode == 'P' and 'transparency' in image.info):
                # An alpha channel: composite over white so transparent
                # pixels do not hash as black.
                background = Image.new('RGB', image.size, (255, 255, 255))
                rgba = image.convert('RGBA')
                background.paste(rgba, mask=rgba.split()[-1])
                image = background
            else:
                image = image.convert('RGB')
            # A copy: the `with` block closes the opened file, but the
            # (possibly transposed/composited) image must stay readable.
            return image.copy()
    except Exception:
        return None


def compute_phash(image_path: Path) -> int | None:
    """
    The 256-bit pHash of the image at `image_path`, as an integer, or None
    when it cannot be computed (corrupt file, unreadable format, ...).

    A failed hash must never fail the scan: the caller counts the image as
    skipped.
    """
    image = _load_for_phash(image_path, mirrored=False)
    if image is None:
        return None
    try:
        import imagehash
        return _imagehash_to_int(imagehash.phash(image, hash_size=16))
    except Exception:
        return None
    finally:
        image.close()


def compute_phash_mirrored(image_path: Path) -> int | None:
    """
    The 256-bit pHash of the left-right mirrored image at `image_path`
    (the optional mirror matching), or None when it cannot be computed.
    """
    image = _load_for_phash(image_path, mirrored=True)
    if image is None:
        return None
    try:
        import imagehash
        return _imagehash_to_int(imagehash.phash(image, hash_size=16))
    except Exception:
        return None
    finally:
        image.close()


def _imagehash_to_int(image_hash) -> int:
    """A 256-bit `imagehash.ImageHash` as a Python int (row-major bits,
    bit-packed: the first element is the most significant bit)."""
    bits = image_hash.hash.flatten().astype(np.uint8)
    packed = np.packbits(bits, bitorder='big')
    return int.from_bytes(packed.tobytes(), 'big')


def phash_to_hex(value: int) -> str:
    """The 64-character hex string of a 256-bit hash (the DB form)."""
    return value.to_bytes(PHASH_BYTES, 'big').hex()


def phash_from_hex(text: str) -> int:
    """The int form of a stored 64-character hex hash."""
    return int.from_bytes(bytes.fromhex(text), 'big')


def hashes_to_bytes(hashes: list[int]) -> np.ndarray:
    """The (N, 32) uint8 matrix of the given 256-bit hashes."""
    raw = b''.join(value.to_bytes(PHASH_BYTES, 'big') for value in hashes)
    return np.frombuffer(raw, dtype=np.uint8).reshape(len(hashes),
                                                      PHASH_BYTES).copy()


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """The Hamming distance (0..256) of two 256-bit hashes, as integers."""
    raw = (hash_a ^ hash_b).to_bytes(PHASH_BYTES, 'big')
    return int(_HAMMING_LUT[np.frombuffer(raw, dtype=np.uint8)].sum())


def _chunk_distances(chunk: np.ndarray, all_bytes: np.ndarray) -> np.ndarray:
    """
    The (len(chunk), len(all_bytes)) uint16 Hamming distance matrix between
    the chunk's hashes and all the hashes.
    """
    distances = np.zeros((chunk.shape[0], all_bytes.shape[0]),
                         dtype=np.uint16)
    for k in range(PHASH_BYTES):
        distances += _HAMMING_LUT[chunk[:, k, None] ^ all_bytes[None, :, k]]
    return distances


def compute_neighbors(hashes: list[int], threshold: int,
                      mirrored_hashes: list[int] | None = None,
                      worker_count: int = 8,
                      should_cancel=None,
                      max_pairs: int | None = None) -> list:
    """
    For every hash, the list of (index, distance, mirrored) of the other
    hashes within `threshold` of it (index != its own).

    `mirrored_hashes`, when given (the mirror-matching option), is the
    256-bit pHash of each image's left-right mirrored version: the pair
    distance is `min(direct, mirrored)` and the `mirrored` flag says which
    was smaller.

    The distance pass runs in a thread pool (the numpy calls release the
    GIL); it checks `should_cancel()` between batches of chunks and raises
    `ScanCancelled` (with a partial result) when it fires.

    When `max_pairs` is given, it raises `TooManyMatches` once the total
    number of stored links passes that count — a guard against a threshold
    so broad that nearly everything matches everything (e.g. random images
    at a high threshold), whose neighbor lists would be unbounded.
    """
    # The self pair is excluded by a `PHASH_BITS + 1` sentinel distance
    # (below); it would be re-included for a threshold above `PHASH_BITS`,
    # so clamp (the distance of two 256-bit hashes cannot exceed it anyway
    # — a higher threshold matches exactly the same pairs).
    threshold = min(threshold, PHASH_BITS)
    from concurrent.futures import ThreadPoolExecutor

    all_bytes = hashes_to_bytes(hashes)
    mirror_bytes = (hashes_to_bytes(mirrored_hashes)
                    if mirrored_hashes is not None else None)
    count = len(hashes)
    neighbors: list = [[] for _ in range(count)]
    starts = list(range(0, count, _DISTANCE_CHUNK))
    # Shared across the pool threads: the total number of stored links,
    # incremented per stored link by `_check_pair_cap` (the cap).
    pair_count = [0]
    pair_count_lock = threading.Lock()

    def work(start: int):
        end = min(start + _DISTANCE_CHUNK, count)
        direct = _chunk_distances(all_bytes[start:end], all_bytes)
        if mirror_bytes is not None:
            mirrored = _chunk_distances(all_bytes[start:end], mirror_bytes)
            mask = mirrored < direct
            np.minimum(direct, mirrored, out=direct)
        else:
            mask = None
        for row in range(end - start):
            i = start + row
            # The self pair (distance 0) is not a neighbor.
            row_distances = direct[row]
            row_distances[i] = PHASH_BITS + 1
            if mask is not None:
                row_mask = mask[row]
                row_mask[i] = False
            indices = np.nonzero(row_distances <= threshold)[0]
            row_neighbours = neighbors[i]
            for j in indices.tolist():
                row_neighbours.append(
                    (int(j), int(row_distances[j]),
                     bool(row_mask[j]) if mask is not None else False))
                if max_pairs is not None:
                    _check_pair_cap(pair_count, pair_count_lock, max_pairs)
        return None

    if worker_count > 1:
        # Submit in batches of `worker_count` chunks so the pool actually
        # overlaps them. One `.result()` per submit would keep at most one
        # chunk in flight at a time, and the pass would run single-threaded
        # no matter the worker count (50k: ~162 s instead of ~17 s).
        # `should_cancel` is checked between batches — the worst-case
        # cancel latency is one batch of chunks (each
        # `_DISTANCE_CHUNK` rows).
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            for batch_start in range(0, len(starts), worker_count):
                if should_cancel is not None and should_cancel():
                    raise ScanCancelled()
                batch = starts[batch_start:batch_start + worker_count]
                futures = [pool.submit(work, start) for start in batch]
                for future in futures:
                    future.result()
    else:
        for start in starts:
            if should_cancel is not None and should_cancel():
                raise ScanCancelled()
            work(start)
    return neighbors


def seed_group(neighbors: list, order_keys: list) -> list:
    """
    The seed-based (non-transitive) groups of the neighbor lists.

    `neighbors[i]` is the (index, distance, mirrored) list of the images
    within the threshold of i (its own entry removed). The lists need not
    be symmetric: with mirror matching the pair distance is
    `min(direct(i, j), hamming(i, mirror_j))`, which is not the same value
    with i and j swapped. An image is therefore "within the threshold of"
    another one when the link exists in *either* direction, and every image
    with a link in either direction is a seed candidate.
    `order_keys[i]` is a comparable tuple, larger first — the caller puts
    in (degree, area, size, path), the degree counting the links in both
    directions — used to order the candidate seeds.

    The image with the most neighbors seeds a group; it takes every
    not-yet-grouped image that is within its threshold in either
    direction; the next seed is chosen from the remainder, and so on. An
    image joins a group only if it meets the threshold with that group's
    representative, so A~B and B~C never force A and C into one group
    (plain connected components would).

    Returns a list of (seed_index, [seed_index, member indices, ...]); the
    members follow the seed, first the images the seed links to (in list
    order), then the images that link only to the seed (in index order).
    Each image is a member of at most one group. A seed whose neighbors
    were all absorbed by earlier groups forms a 1-image group; a caller
    that shows the groups decides whether to drop it.
    """
    # `linked[i]`: the indices i has a link with in at least one direction
    # (the link may point either way — the pair distance is not symmetric
    # under mirror matching).
    linked = [set() for _ in range(len(neighbors))]
    for i, links in enumerate(neighbors):
        for (j, _distance, _mirrored) in links:
            linked[i].add(j)
            linked[j].add(i)
    unassigned = {i for i in range(len(neighbors)) if linked[i]}
    groups = []
    for seed in sorted(unassigned, key=lambda i: order_keys[i], reverse=True):
        if seed not in unassigned:
            # Already absorbed by an earlier seed.
            continue
        members = [seed]
        outgoing = set()
        for (j, _distance, _mirrored) in neighbors[seed]:
            outgoing.add(j)
            if j in unassigned:
                members.append(j)
                unassigned.discard(j)
        for j in sorted(linked[seed] - outgoing):
            # A link that only exists in the other direction (the pair
            # distance is not symmetric under mirror matching).
            if j in unassigned:
                members.append(j)
                unassigned.discard(j)
        # The seed is grouped now: it must not be claimed again by a later
        # seed that links to it.
        unassigned.discard(seed)
        groups.append((seed, members))
    return groups
