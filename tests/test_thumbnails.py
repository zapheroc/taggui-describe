"""
Thumbnail generation and the on-disk thumbnail cache's best-effort contract:

- `get_thumbnail_cache_dir` never raises when the cache directory cannot
  be created (permissions, a regular file blocking the path, a read-only
  file system) — it just means there is no cache
- `ThumbnailGenerationTask.run` never raises: a cache failure degrades to
  a direct decode without cache, and a decode failure to a null image
  (which the `thumbnail_ready` slot skips)
- `ThumbnailCacheEvictionTask.run` never raises either (the cache is a
  disposable optimization — "failures to read, write, or evict it are
  always best-effort and never surface as errors", `thumbnail_cache.py`)

The regressions:

- m5: the cache directory's `mkdir` was unguarded, so an uncreatable
  directory made EVERY thumbnail task for an image with a content hash
  raise inside `run()` — PySide6 prints "Error calling Python override of
  QRunnable::run()" per image and the app runs with no thumbnails at all
- n2: crash-leftover `.tmp` files (in-flight save artifacts) counted as
  cache entries, so one leftover could push the cache over its size limit
  and evict valid `.jpg` entries at startup
"""
from pathlib import Path

from utils.thumbnail_cache import (clear_cache, evict_to_limit,
                                   get_cache_path, get_cache_size_bytes,
                                   get_thumbnail_cache_dir)
from utils.thumbnail_generation import (ThumbnailCacheEvictionTask,
                                        ThumbnailGenerationTask,
                                        ThumbnailGenerationWorker)

from tests.helpers import make_image


def _block_cache_dir(tmp_path: Path, monkeypatch):
    """Point the platform cache directory at a temp dir with a REGULAR
    FILE at `<xdg>/taggui-describe`, so the cache directory's
    `mkdir(parents=True)` raises `NotADirectoryError` (an `OSError`)."""
    cache_base = tmp_path / 'xdg-cache'
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache_base))
    blocker = cache_base / 'taggui-describe'
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_text('not a directory')
    return cache_base / 'taggui-describe' / 'thumbnails'


def _fresh_cache_dir(tmp_path: Path, monkeypatch) -> Path:
    """Point the platform cache directory at a fresh (creatable) temp dir
    and return the cache directory itself."""
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'xdg-cache'))
    return get_thumbnail_cache_dir()


class TestUncreatableCacheDirectory:
    def test_get_thumbnail_cache_dir_does_not_raise(self, tmp_path,
                                                     monkeypatch):
        blocked = _block_cache_dir(tmp_path, monkeypatch)
        # Returns the (nonexistent) path without raising: a missing cache
        # directory is not an error, it just means there is no cache.
        assert get_thumbnail_cache_dir() == blocked

    def test_cache_path_does_not_raise(self, tmp_path, monkeypatch):
        _block_cache_dir(tmp_path, monkeypatch)
        path = get_cache_path('deadbeef', 100)
        assert path.name == 'deadbeef_100.jpg'

    def test_thumbnail_task_degrades_to_a_plain_decode(self, tmp_path,
                                                       monkeypatch):
        # The reported regression: every task for an image WITH a content
        # hash raised inside `run()` (the unguarded `mkdir`), so the app
        # ran with no thumbnails at all. `run` must deliver a real
        # (uncached) thumbnail instead.
        expected_dir = _block_cache_dir(tmp_path, monkeypatch)
        image_path = make_image(tmp_path / 'image.png')

        worker = ThumbnailGenerationWorker()
        ready = []
        worker.thumbnail_ready.connect(
            lambda row, image, generation: ready.append(image))
        registry = set()
        task = ThumbnailGenerationTask(0, image_path, 100, 1, worker,
                                       registry, content_hash='deadbeef')

        task.run()  # must not raise

        # The null image is skipped by the `thumbnail_ready` slot, so a
        # delivered (non-null) image proves the fallback decode ran — and
        # the task removed itself from the registry.
        assert len(ready) == 1
        assert not ready[0].isNull()
        assert task not in registry
        # Nothing was cached (the directory does not exist).
        assert not expected_dir.exists()

    def test_thumbnail_task_degrades_to_a_null_image(self, tmp_path,
                                                     monkeypatch):
        # Even a decode failure must not escape `run`: the task then
        # emits a null image (skipped by the `thumbnail_ready` slot) and
        # the row simply stays thumbnail-less.
        _block_cache_dir(tmp_path, monkeypatch)
        image_path = make_image(tmp_path / 'image.png')

        worker = ThumbnailGenerationWorker()
        ready = []
        worker.thumbnail_ready.connect(
            lambda row, image, generation: ready.append(image))
        task = ThumbnailGenerationTask(0, image_path, 100, 1, worker,
                                       set(), content_hash='deadbeef')
        def _cache_boom():
            raise RuntimeError('cache boom')

        def _decode_boom():
            raise RuntimeError('decode boom')

        monkeypatch.setattr(task, '_generate_thumbnail', _cache_boom)
        monkeypatch.setattr(task, '_decode', _decode_boom)

        task.run()  # must not raise

        assert len(ready) == 1
        assert ready[0].isNull()

    def test_eviction_task_does_not_raise(self, tmp_path, monkeypatch):
        import utils.thumbnail_generation as generation_module
        _block_cache_dir(tmp_path, monkeypatch)

        def _boom(max_bytes):
            raise OSError('eviction boom')

        # The task calls the name binding in its own module.
        monkeypatch.setattr(generation_module, 'evict_to_limit', _boom)

        registry = set()
        task = ThumbnailCacheEvictionTask(1024, registry)

        task.run()  # must not raise

        assert task not in registry


class TestTempFileCacheAccounting:
    # Regression (n2): `_is_cache_file` matched both `.jpg` and `.tmp`, so
    # a crash-leftover temp file (an in-flight save artifact) counted as a
    # cache entry — one leftover could push the cache over its size limit
    # (evicting valid `.jpg` entries at startup) and the eviction loop
    # could even delete a `.tmp` a running session is still writing.

    def test_cache_size_ignores_temp_files(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x' * 100)
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x' * (4 * 1024 * 1024))
        assert get_cache_size_bytes() == 100

    def test_eviction_ignores_temp_files(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x' * 100)
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x' * (4 * 1024 * 1024))
        # The `.jpg` total (100 B) is under the limit; the `.tmp` (4 MiB)
        # would push it over only if it were counted.
        evict_to_limit(1024)
        assert (cache_dir / 'aaa.jpg').is_file()  # not evicted
        # A temp file is never evicted (it may belong to a running save).
        assert (cache_dir / 'bbb.jpg.1.2.tmp').is_file()

    def test_clear_cache_deletes_temp_files_too(self, tmp_path, monkeypatch):
        cache_dir = _fresh_cache_dir(tmp_path, monkeypatch)
        (cache_dir / 'aaa.jpg').write_bytes(b'x')
        (cache_dir / 'bbb.jpg.1.2.tmp').write_bytes(b'x')
        # `clear_cache` is the one operation that removes the leftovers
        # (existing behavior — keep it green).
        assert clear_cache() == 2
