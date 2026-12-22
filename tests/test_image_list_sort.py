"""
The Images pane's "Sort by" row (fork addition; see the "Image list
sorting" section of AGENTS.md): the nine `ImageListSortBy` fields and
their keys (case-sensitive, the path as the tie-break of every field),
the persisted `image_list_sort_by` / `image_list_sort_order` settings,
the load-time fast path for the default (Path, Ascending) order, the
reorder itself (one model reset, the identity-based no-op check, the
history clear, the duplicate positions following the new order), the
deferred `Token count` sort (the background `TokenCountTask` and the
`token_sort_ready` selection restore), and the refresh's re-sort (and
the default sort's deliberate no-re-sort).
"""
import os
import threading
import time
from pathlib import Path

from PySide6.QtCore import (QCoreApplication, QEvent, QItemSelectionModel,
                            QModelIndex, Qt)

from models.image_list_model import ImageListModel, RefreshResult
from models.image_storage import write_caption_file
from models.proxy_image_list_model import ProxyImageListModel
from utils.enums import ImageListSortBy, SortOrder
from utils.image import Image
from utils.settings import get_settings, get_tag_separator
from utils.thumbnail_generation import ThumbnailGenerationTask

from tests.helpers import make_duplicate, make_image


# --- Local helpers ------------------------------------------------------------

def _names(model) -> list[str]:
    return [image.path.name for image in model.images]


def _seed(directory: Path, name: str, tags=(), description='',
          sub: str | None = None, size=(64, 48)) -> Path:
    """Create an image with a caption file next to it (the caption file
    is what the database-mode load imports into the record)."""
    path = directory / sub / name if sub else directory / name
    make_image(path, size=size)
    if tags or description:
        write_caption_file(path, list(tags), description,
                           get_tag_separator())
    return path


def _standard_directory(directory: Path) -> None:
    """a: 3 tags, b: 2 tags, c: 1 tag (the tag-count sort test's data)."""
    _seed(directory, 'a.png', ['delta', 'alpha', 'charlie'], 'desc a')
    _seed(directory, 'b.png', ['bravo', 'alpha'], 'desc b')
    _seed(directory, 'c.png', ['alpha'], '')


def _set_sort(settings, sort_by: str, descending: bool = False) -> None:
    settings.setValue('image_list_sort_by', sort_by)
    settings.setValue('image_list_sort_order',
                      (SortOrder.DESCENDING.value if descending
                       else SortOrder.ASCENDING.value))


def _process_until(condition, timeout: float = 10.0) -> None:
    """Spin the event loop until `condition()` holds (worker-thread signals
    are delivered to the GUI thread asynchronously)."""
    deadline = time.monotonic() + timeout
    while not condition() and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert condition(), 'condition not met within timeout'


def _wait_for_saves(model, qtbot) -> None:
    """Wait until the batch saves have run and their results processed."""
    qtbot.waitUntil(lambda: not model._save_tasks
                    and not model._image_save_generation, timeout=30_000)


def _fake_stat(monkeypatch, overrides: dict[Path, dict]) -> None:
    """Install an `os.stat` that reports the overridden `size`,
    `mtime_ns` or `ctime_ns` for the given paths (real values elsewhere).

    `st_ctime` cannot be set from userspace, and a random PNG's size is
    not deterministic, so the file-size and created-time tests fake the
    stat results. The sort key only reads `st_size` / `st_mtime_ns` /
    `st_ctime_ns`, so the override is returned as a lightweight object
    exposing just those (a real `os.stat_result` rebuilt from a list has
    `None` for the `_ns` fields).
    """
    class _FakeStat:
        def __init__(self, **fields):
            self.__dict__.update(fields)

    real_stat = os.stat

    def fake_stat(path, *args, **kwargs):
        result = real_stat(path, *args, **kwargs)
        path = Path(path)
        if path in overrides:
            override = overrides[path]
            return _FakeStat(
                st_size=override.get('size', result.st_size),
                st_mtime_ns=override.get('mtime_ns', result.st_mtime_ns),
                st_ctime_ns=override.get('ctime_ns', result.st_ctime_ns))
        return result

    monkeypatch.setattr(os, 'stat', fake_stat)


# --- Sort keys ----------------------------------------------------------------

class TestSortKeys:

    def test_path_sort_compares_path_parts(self, image_list_model,
                                           load_images):
        # Parts comparison (not string comparison): 'a/b.png' sorts before
        # 'a-b.png' ('a' < 'a-b.png' as a path part), while as strings
        # 'a-b.png' ('-' 0x2D) would come before 'a/b.png' ('/' 0x2F).
        created: list[Path] = []

        def populate(directory):
            for name in ('a.png', 'a-b.png', 'b.png', 'c.png'):
                created.append(_seed(directory, name))
            created.append(_seed(directory, 'b.png', sub='a'))
            created.sort()

        model = load_images(populate)
        assert [image.path for image in model.images] == created
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.PATH.value, descending=True)
        assert model.sort_images() is True
        assert [image.path for image in model.images] == list(
            reversed(created))

    def test_name_sort_differs_from_path(self, image_list_model,
                                         load_images, tmp_path):
        # a/b.png vs b/a.png: the path order has a/b.png first, the name
        # order b/a.png first ('a.png' < 'b.png'); the two 'a.png' names
        # tie and fall back to the path.
        def populate(directory):
            _seed(directory, 'b.png', sub='a')
            _seed(directory, 'a.png', sub='b')
            _seed(directory, 'a.png', sub='sub')

        model = load_images(populate)
        directory = tmp_path / 'images'
        assert [str(image.path.relative_to(directory))
                for image in model.images] == ['a/b.png', 'b/a.png',
                                               'sub/a.png']
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.NAME.value)
        assert model.sort_images() is True
        assert [str(image.path.relative_to(directory))
                for image in model.images] == ['b/a.png', 'sub/a.png',
                                               'a/b.png']

    def test_name_sort_is_case_sensitive(self, image_list_model,
                                         load_images):
        # 'B' (0x42) sorts before 'a' (0x61); taggui-plus casefolds, this
        # port deliberately does not.
        def populate(directory):
            _seed(directory, 'B.png')
            _seed(directory, 'a.png')

        model = load_images(populate)
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.NAME.value)
        assert model.sort_images() is False  # already in that order
        assert _names(model) == ['B.png', 'a.png']

    def test_modified_sort(self, image_list_model, load_images):
        def populate(directory):
            paths = [_seed(directory, name)
                     for name in ('a.png', 'b.png', 'c.png')]
            # One day apart: a oldest, c newest.
            base = 1_700_000_000
            for offset, path in enumerate(paths):
                os.utime(path, ns=(base, base + offset * 86_400 * 10**9))

        model = load_images(populate)
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.MODIFIED_TIME.value)
        # The ascending order is the scan order already (a, b, c were
        # created, and stamped, in that order): a no-op.
        assert model.sort_images() is False
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        _set_sort(settings, ImageListSortBy.MODIFIED_TIME.value,
                  descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['c.png', 'b.png', 'a.png']

    def test_created_sort(self, image_list_model, load_images, tmp_path,
                          monkeypatch):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        base = 1_700_000_000
        _fake_stat(monkeypatch, {
            directory / 'a.png': {'ctime_ns': base + 3 * 10**9},
            directory / 'b.png': {'ctime_ns': base + 1 * 10**9},
            directory / 'c.png': {'ctime_ns': base + 2 * 10**9},
        })
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.CREATED_TIME.value)
        assert model.sort_images() is True
        assert _names(model) == ['b.png', 'c.png', 'a.png']

    def test_file_size_sort(self, image_list_model, load_images, tmp_path,
                            monkeypatch):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        _fake_stat(monkeypatch, {
            directory / 'a.png': {'size': 300},
            directory / 'b.png': {'size': 100},
            directory / 'c.png': {'size': 200},
        })
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.FILE_SIZE.value)
        assert model.sort_images() is True
        assert _names(model) == ['b.png', 'c.png', 'a.png']
        _set_sort(settings, ImageListSortBy.FILE_SIZE.value,
                  descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['a.png', 'c.png', 'b.png']

    def test_stat_failure_sorts_as_oldest_smallest(
            self, image_list_model, load_images, tmp_path, monkeypatch):
        def populate(directory):
            for name in ('a.png', 'b.png', 'c.png'):
                _seed(directory, name)

        model = load_images(populate)
        directory = tmp_path / 'images'
        (directory / 'b.png').unlink()
        # Deterministic sizes (a random PNG's size is not): a < c.
        _fake_stat(monkeypatch, {
            directory / 'a.png': {'size': 100},
            directory / 'c.png': {'size': 200},
        })
        settings = get_settings()
        # File size: the missing file counts as size 0 (first ascending)...
        _set_sort(settings, ImageListSortBy.FILE_SIZE.value)
        assert model.sort_images() is True
        assert _names(model) == ['b.png', 'a.png', 'c.png']
        # ...and modified time as time 0 (first ascending; a and c keep
        # their real, creation-time order).
        _set_sort(settings, ImageListSortBy.MODIFIED_TIME.value)
        assert model.sort_images() is False  # already in that order
        assert _names(model) == ['b.png', 'a.png', 'c.png']
        _set_sort(settings, ImageListSortBy.MODIFIED_TIME.value,
                  descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['c.png', 'a.png', 'b.png']

    def test_resolution_sort(self, image_list_model, load_images):
        def populate(directory):
            _seed(directory, 'big.png', size=(64, 48))    # 3072
            _seed(directory, 'small.png', size=(32, 32))  # 1024
            _seed(directory, 'tiny.png', size=(16, 48))   # 768

        model = load_images(populate)
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.RESOLUTION.value)
        assert model.sort_images() is True
        assert _names(model) == ['tiny.png', 'small.png', 'big.png']
        _set_sort(settings, ImageListSortBy.RESOLUTION.value,
                  descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['big.png', 'small.png', 'tiny.png']

    def test_resolution_key_unknown_dimensions_is_zero(self,
                                                       image_list_model):
        key = image_list_model._build_sort_key(ImageListSortBy.RESOLUTION)
        unknown = Image(Path('/x/unknown.png'), None)
        known = Image(Path('/x/known.png'), (4, 6))
        assert key(unknown)[0] == 0
        assert key(known)[0] == 24
        # The path tie-break is present in both.
        assert key(unknown)[1] == unknown.path

    def test_tag_count_sort(self, image_list_model, load_images):
        model = load_images(_standard_directory)  # a: 3, b: 2, c: 1
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is True
        assert _names(model) == ['c.png', 'b.png', 'a.png']
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value,
                  descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['a.png', 'b.png', 'c.png']

    def test_description_length_sort(self, image_list_model, load_images):
        def populate(directory):
            _seed(directory, 'a.png', description='xy')  # 2
            _seed(directory, 'b.png', description='')    # 0
            _seed(directory, 'c.png', description='xyz')  # 3

        model = load_images(populate)
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.DESCRIPTION_LENGTH.value)
        assert model.sort_images() is True
        assert _names(model) == ['b.png', 'a.png', 'c.png']

    def test_token_count_key_uses_tokens_filter_convention(
            self, image_list_model, clip_tokenizer):
        # The key reads the cache the `Token count` sort fills; the cache
        # entry's count is computed with the `tokens:` filter's expression
        # (the tag separator joins the tags; 2 subtracted for the
        # start-of-text and newline tokens).
        image_list_model.set_tokenizer(clip_tokenizer)
        separator = get_tag_separator()
        image = Image(Path('/x/one.png'), None, ['alpha', 'beta'])
        caption = separator.join(image.tags)
        expected = len(clip_tokenizer(caption).input_ids) - 2
        image_list_model._token_counts[image.path] = (caption, expected)
        key = image_list_model._build_sort_key(ImageListSortBy.TOKEN_COUNT)
        assert key(image)[0] == expected
        # An image without a cached count sorts as 0 (until the background
        # task computes it).
        other = Image(Path('/x/two.png'), None, ['gamma'])
        assert key(other)[0] == 0


# --- The reorder ----------------------------------------------------------------

class TestReorder:

    def test_reorder_is_one_reset_without_data_changed(self,
                                                       image_list_model,
                                                       load_images):
        model = load_images(_standard_directory)
        settings = get_settings()
        resets = []
        original_begin = model.beginResetModel

        def counting_begin():
            resets.append(1)
            original_begin()

        model.beginResetModel = counting_begin
        changes = []

        def on_data_changed(first, last, roles=None):
            # Thumbnails keep arriving after the load; only the
            # non-thumbnail emissions count (delivered with no roles).
            if roles and Qt.ItemDataRole.DecorationRole in roles:
                return
            changes.append((first.row(), last.row()))

        model.dataChanged.connect(on_data_changed)
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is True
        # One model reset, and no `dataChanged` for the reorder itself (the
        # reset re-lays every row out).
        assert resets == [1]
        assert changes == []

    def test_noop_when_already_sorted(self, image_list_model, load_images):
        model = load_images(_standard_directory)  # scan order = Path ascending
        settings = get_settings()
        # The default (Path, Ascending) is already the list's order.
        _set_sort(settings, ImageListSortBy.PATH.value)
        assert model.sort_images() is False
        _set_sort(settings, ImageListSortBy.PATH.value, descending=True)
        assert model.sort_images() is True
        # The same sort again: the identity check reports no change.
        assert model.sort_images() is False
        assert _names(model) == ['c.png', 'b.png', 'a.png']

    def test_noop_check_with_equal_duplicates(self, image_list_model,
                                              load_images):
        # Two byte-identical images share tags (one record): the Tag count
        # field is a tie, so the path tie-break decides.
        def populate(directory):
            first = _seed(directory, 'a.png', ['alpha'])
            make_duplicate(first, directory / 'b.png')

        model = load_images(populate)
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is False  # scan order stands
        _set_sort(settings, ImageListSortBy.PATH.value, descending=True)
        assert model.sort_images() is True
        assert _names(model) == ['b.png', 'a.png']
        # And back: the tie-break restores the scan order (a real reorder,
        # so the identity check must report it).
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is True
        assert _names(model) == ['a.png', 'b.png']

    def test_reorder_clears_history_and_rebuilds_maps(self,
                                                      image_list_model,
                                                      load_images, qtbot,
                                                      tmp_path):
        def populate(directory):
            first = _seed(directory, 'a.png', ['alpha'])
            make_duplicate(first, directory / 'b.png')
            _seed(directory, 'c.png', ['gamma'], 'desc')

        model = load_images(populate)
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        assert (model.images[0].duplicate_count,
                model.images[0].duplicate_position) == (2, 1)
        assert (model.images[1].duplicate_count,
                model.images[1].duplicate_position) == (2, 2)
        # A pending undo entry (the history stores tags by row position)...
        model.add_tags(['omega'], [model.index(0, 0)])
        _wait_for_saves(model, qtbot)
        assert model.undo_stack
        assert model.newest_history_item is not None
        notifications = []
        model.update_undo_and_redo_actions_requested.connect(
            lambda: notifications.append(1))
        old_thumbnail_generation = model.thumbnail_generation
        # The reorder invalidates the position-based history...
        settings = get_settings()
        _set_sort(settings, ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is True
        assert not model.undo_stack
        assert not model.redo_stack
        assert model.newest_history_item is None
        assert notifications == [1]
        # ...moves the rows (c: 1 tag first; a and b now have 2 tags,
        # the save synced the duplicate copy)...
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # ...and the duplicate positions follow the new row order.
        assert model.images[1].duplicate_position == 1
        assert model.images[2].duplicate_position == 2
        # The row map is rebuilt for the new positions...
        directory = tmp_path / 'images'
        assert model.path_to_row(directory / 'c.png') == 0
        assert model.path_to_row(directory / 'a.png') == 1
        assert model.path_to_row(directory / 'b.png') == 2
        # ...and the in-flight thumbnail tasks are re-keyed.
        assert model.thumbnail_generation == old_thumbnail_generation + 1

    def test_reorder_restarts_stalled_thumbnail_generation(
            self, image_list_model, load_images, monkeypatch):
        # Regression (M1): the reorder used to discard the in-flight
        # thumbnail pass (the generation bump) without restarting it — a
        # row whose thumbnail had not finished generating at sort time
        # stayed thumbnail-less forever (and a refresh's full pass,
        # started just before a re-sort, was invalidated without being
        # restarted).
        # Stall every thumbnail task: it runs, emits nothing, and never
        # leaves the registry (the real `run`'s cleanup never runs).
        monkeypatch.setattr(ThumbnailGenerationTask, 'run',
                            lambda self: None)

        model = load_images(_standard_directory)  # a: 3 tags, b: 2, c: 1
        # The load's own thumbnail passes (the per-chunk start plus the
        # full pass at load end) are all stalled: none completed, and none
        # left the registry.
        stalled = len(model._running_tasks)
        assert stalled > 0
        assert all(image.thumbnail is None for image in model.images)

        _set_sort(get_settings(), ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is True
        assert _names(model) == ['c.png', 'b.png', 'a.png']
        # The reorder discarded the stalled pass AND started a fresh one
        # for every row that still lacks a thumbnail (all of them).
        assert len(model._running_tasks) == stalled + len(model.images)

    def test_sort_during_load_is_discarded(self, image_list_model,
                                           load_images):
        model = load_images(_standard_directory)
        model.directory_load_worker = object()  # a load in flight
        _set_sort(get_settings(), ImageListSortBy.TAG_COUNT.value)
        assert model.sort_images() is False
        assert _names(model) == ['a.png', 'b.png', 'c.png']  # untouched
        model.directory_load_worker = None


# --- Load-time sort -------------------------------------------------------------

class TestLoadTimeSort:

    def test_default_load_skips_the_sort_pass(self, image_list_model,
                                              load_images):
        model = load_images(_standard_directory)
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        # The default (Path, Ascending) is the scan order: the load's own
        # sort pass reports nothing to do (the fast path — no keys, no
        # `sorted()` call, no reset).
        assert model._sort_loaded_images() is False

    def test_load_with_persisted_sort_starts_one_full_thumbnail_pass(
            self, image_list_model, load_images, monkeypatch):
        # Regression (R2): M1 made the reorder restart the thumbnail pass,
        # but `on_directory_loaded` then started ANOTHER full pass at the
        # end of the load, invalidating the first — with a persisted
        # non-default sort, every image was decoded twice on every load.
        # Stall every thumbnail task: it runs, emits nothing, and never
        # leaves the registry (the real `run`'s cleanup never runs), so
        # `model._running_tasks` counts every task ever created.
        monkeypatch.setattr(ThumbnailGenerationTask, 'run',
                            lambda self: None)
        _set_sort(get_settings(), ImageListSortBy.TAG_COUNT.value)
        model = load_images(_standard_directory)
        assert _names(model) == ['c.png', 'b.png', 'a.png']  # reordered
        # Exactly two passes: the per-chunk one (len images, discarded by
        # the load-end bump) and ONE full one — the reorder's (the
        # load-end pass is gated on `reordered`).
        assert len(model._running_tasks) == 2 * len(model.images)

    def test_default_load_starts_the_load_end_thumbnail_pass(
            self, image_list_model, load_images, monkeypatch):
        # The load-end pass must still run when the load's sort did not
        # reorder (the R2 gate is on `reordered`, not on the sort
        # settings).
        monkeypatch.setattr(ThumbnailGenerationTask, 'run',
                            lambda self: None)
        model = load_images(_standard_directory)
        # Per-chunk pass (discarded by the load-end bump) + the load-end
        # full pass.
        assert len(model._running_tasks) == 2 * len(model.images)

    def test_load_applies_the_persisted_sort(self, image_list_model,
                                             load_images):
        def populate(directory):
            first = _seed(directory, 'a.png', ['alpha'])
            make_duplicate(first, directory / 'b.png')
            _seed(directory, 'c.png')  # unique: no tags

        _set_sort(get_settings(), ImageListSortBy.TAG_COUNT.value)
        model = load_images(populate)  # c: 0 tags, a and b: 1 tag
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # The duplicate positions follow the sorted rows (a unique image
        # has no position)...
        assert model.images[0].duplicate_position == 0
        assert (model.images[1].duplicate_count,
                model.images[1].duplicate_position) == (2, 1)
        assert (model.images[2].duplicate_count,
                model.images[2].duplicate_position) == (2, 2)
        # ...and a non-default load-time sort is a no-op when re-applied
        # (the list is already in the sort order).
        assert model.sort_images() is False

    def test_load_applies_the_persisted_descending_sort(
            self, image_list_model, load_images):
        _set_sort(get_settings(), ImageListSortBy.TAG_COUNT.value,
                  descending=True)
        model = load_images(_standard_directory)
        assert _names(model) == ['a.png', 'b.png', 'c.png']

    def test_unknown_stored_sort_falls_back_to_path(self, image_list_model,
                                                    load_images):
        get_settings().setValue('image_list_sort_by', 'Bogus')
        get_settings().setValue('image_list_sort_order', 'Bogus order')
        model = load_images(_standard_directory)
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        assert model._current_sort() == (ImageListSortBy.PATH,
                                         SortOrder.ASCENDING)


# --- The deferred Token count sort -------------------------------------------------

class TestTokenSort:

    @staticmethod
    def _expected_counts(model, tokenizer) -> dict[Path, int]:
        """The per-image count as the `tokens:` filter computes it."""
        return {image.path: len(
            tokenizer(model.tag_separator.join(image.tags)).input_ids) - 2
            for image in model.images}

    def test_token_sort_without_tokenizer_sorts_zero(self, image_list_model,
                                                     load_images, qtbot):
        model = load_images(_standard_directory)
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)
        # No tokenizer (the model is only used without the window's): no
        # background task, and every count is zero, so the path tie-break
        # keeps the scan order (a no-op).
        assert model.sort_images() is False
        assert model._token_counts == {}
        # The registry still holds the load's thumbnail tasks; once they
        # are drained, no (token) task of the sort is left in it.
        qtbot.waitUntil(lambda: not model._running_tasks, timeout=60_000)
        assert _names(model) == ['a.png', 'b.png', 'c.png']

    def test_token_sort_defers_and_completes(self, image_list_model,
                                             load_images, qtbot,
                                             clip_tokenizer):
        model = load_images(_standard_directory)
        model.set_tokenizer(clip_tokenizer)
        expected = self._expected_counts(model, clip_tokenizer)
        assert len(set(expected.values())) > 1  # a, b, c really differ
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)
        payloads = []
        model.token_sort_ready.connect(
            lambda reordered: payloads.append(reordered))
        # The counts are not cached yet: the sort waits for the task...
        assert model.sort_images() is False
        assert _names(model) == ['a.png', 'b.png', 'c.png']  # still scan
        blocker = qtbot.waitSignal(model.token_sort_ready, timeout=60_000)
        blocker.wait()
        # ...and the re-application reordered the list (payload True)...
        assert payloads == [True]
        by_count = sorted(model.images,
                          key=lambda image: (expected[image.path],
                                             image.path))
        assert _names(model) == [image.path.name for image in by_count]
        # The task filled the cache (caption text + count)...
        for image in model.images:
            caption = model.tag_separator.join(image.tags)
            assert model._token_counts[image.path] == (
                caption, expected[image.path])
        # ...and a re-sort now runs synchronously (every count is cached):
        # no new task, and the no-op check reports the list is sorted.
        assert model.sort_images() is False
        qtbot.waitUntil(lambda: not model._running_tasks, timeout=60_000)

    def test_superseded_token_task_is_discarded(self, image_list_model,
                                                load_images, qtbot,
                                                clip_tokenizer):
        model = load_images(_standard_directory)
        model.set_tokenizer(clip_tokenizer)
        expected = self._expected_counts(model, clip_tokenizer)
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)
        payloads = []
        model.token_sort_ready.connect(
            lambda reordered: payloads.append(reordered))
        # Two back-to-back token sorts: the first task is superseded by the
        # second's generation bump.
        assert model.sort_images() is False
        assert model.sort_images() is False
        # Wait for both tasks to finish running (they drop themselves from
        # the registry), then deliver their results...
        qtbot.waitUntil(lambda: not model._running_tasks, timeout=60_000)
        QCoreApplication.processEvents()
        # ...only the surviving task re-applied the sort.
        assert payloads == [True]
        by_count = sorted(model.images,
                          key=lambda image: (expected[image.path],
                                             image.path))
        assert _names(model) == [image.path.name for image in by_count]

    def test_directory_load_discards_token_task(self, image_list_model,
                                                load_images, qtbot, tmp_path,
                                                clip_tokenizer):
        model = load_images(_standard_directory)
        model.set_tokenizer(clip_tokenizer)
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)
        payloads = []
        model.token_sort_ready.connect(
            lambda reordered: payloads.append(reordered))
        assert model.sort_images() is False  # starts the task
        # Back to the default sort, so the re-load takes the fast path and
        # starts no task of its own...
        _set_sort(get_settings(), ImageListSortBy.PATH.value)
        blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
        model.load_directory(tmp_path / 'images')
        blocker.wait()
        # ...and once the discarded task has finished running, none of its
        # results were applied: no reorder, no cache, no signal.
        qtbot.waitUntil(lambda: not model._running_tasks, timeout=60_000)
        QCoreApplication.processEvents()
        assert payloads == []
        assert model._token_counts == {}
        assert _names(model) == ['a.png', 'b.png', 'c.png']

    def test_tokenizer_failure_keeps_the_sort_working(self, image_list_model,
                                                      load_images, qtbot,
                                                      tmp_path):
        # The tokenizer raising on one caption must not escape the worker
        # thread (an uncaught exception on a QThreadPool worker aborts the
        # process, as the sibling tasks' per-item guards protect against)
        # and must not stall the sort: the failing image keeps its zero
        # count, the others sort, and the signal fires.
        class _ExplodingTokenizer:
            # One token per tag (plus the 2 the count's -2 removes), and a
            # refusal of the caption containing `boom_fragment`.
            def __init__(self, separator: str, boom_fragment: str):
                self.separator = separator
                self.boom_fragment = boom_fragment

            def __call__(self, text: str):
                if self.boom_fragment in text:
                    raise RuntimeError(f'tokenizer refused {text!r}')

                class _Encoding:
                    def __init__(self, n: int):
                        self.input_ids = list(range(n))

                return _Encoding(len(text.split(self.separator)) + 2)

        model = load_images(_standard_directory)
        model.set_tokenizer(
            _ExplodingTokenizer(model.tag_separator, 'delta'))
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)
        payloads = []
        model.token_sort_ready.connect(
            lambda reordered: payloads.append(reordered))
        assert model.sort_images() is False  # starts the task
        blocker = qtbot.waitSignal(model.token_sort_ready, timeout=60_000)
        blocker.wait()
        # The re-application reordered (a's caption was refused and keeps
        # its zero count, so it sorts first: a: 0, c: 1, b: 2)...
        assert payloads == [True]
        assert _names(model) == ['a.png', 'c.png', 'b.png']
        # ...and the cache holds the computed counts, the refused caption
        # with a zero count (like an empty one, so the sort completes and
        # the caption is recomputed only when it changes)...
        directory = tmp_path / 'images'
        assert model._token_counts[directory / 'a.png'] == (
            'delta, alpha, charlie', 0)
        assert model._token_counts[directory / 'b.png'] == ('bravo, alpha',
                                                            2)
        assert model._token_counts[directory / 'c.png'] == ('alpha', 1)
        # ...and the registry is clean once the task has finished running.
        qtbot.waitUntil(lambda: not model._running_tasks, timeout=60_000)


# --- The refresh's re-sort --------------------------------------------------------

class TestRefreshResort:

    def test_apply_refresh_result_appends_batched_and_prunes_token_cache(
            self, image_list_model, load_images, tmp_path):
        model = load_images(_standard_directory)
        directory = tmp_path / 'images'
        # Prime the token cache for every image (fake counts: the test is
        # about which entries the refresh keeps).
        for image in model.images:
            model._token_counts[image.path] = (
                model.tag_separator.join(image.tags), 100)
        (directory / 'b.png').unlink()
        new_path = make_image(directory / 'd.png')
        new_image = Image(new_path, (64, 48), ['d tag'], 'd desc')
        inserts = []
        original_begin = model.beginInsertRows

        def counting_begin(parent, first, last):
            inserts.append((first, last))
            original_begin(parent, first, last)

        model.beginInsertRows = counting_begin
        structure_changed, _ = model.apply_refresh_result(
            RefreshResult(directory, [new_image], {directory / 'b.png'},
                          {}))
        assert structure_changed
        # One batched insertion for all the added files...
        assert inserts == [(2, 2)]
        # ...the removed image's cached count is pruned (the new image's
        # path is simply not cached yet)...
        assert model.path_to_row(directory / 'b.png') is None
        assert model.path_to_row(directory / 'd.png') == 2
        assert set(model._token_counts) == {directory / 'a.png',
                                            directory / 'c.png'}
        # ...and the row map covers the new list.
        assert model.path_to_row(directory / 'a.png') == 0
        assert model.path_to_row(directory / 'c.png') == 1

    def test_refresh_resorts_with_non_default_sort(self, main_window,
                                                   load_window_images,
                                                   tmp_path):
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png', ['t3', 't4', 't5'])
            _seed(directory, 'c.png', ['t6'])

        load_window_images(populate)
        image_list = main_window.image_list
        # Sort by tag count (c: 1, a: 2, b: 3)...
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.TAG_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # ...a file with the most tags lands where the sort puts it...
        new_path = make_image(tmp_path / 'images' / 'd.png')
        write_caption_file(new_path, ['t7', 't8', 't9', 't10'], '',
                           get_tag_separator())
        main_window.refresh_changed_image_files()
        # The re-sort happens in `on_refresh_complete`, right after the
        # rows are applied (one synchronous slot): the new row count means
        # it is done.
        _process_until(lambda: model.rowCount() == 4)
        assert _names(model) == ['c.png', 'a.png', 'b.png', 'd.png']

    def test_refresh_leaves_default_sort_alone(self, main_window,
                                               load_window_images, tmp_path):
        def populate(directory):
            _seed(directory, 'b.png')
            _seed(directory, 'a.png')

        load_window_images(populate)
        model = main_window.image_list_model
        assert _names(model) == ['a.png', 'b.png']  # scan order
        make_image(tmp_path / 'images' / 'c.png')
        main_window.refresh_changed_image_files()
        _process_until(lambda: model.rowCount() == 3)
        # The added file stays at the end until an explicit sort.
        assert _names(model) == ['a.png', 'b.png', 'c.png']


# --- The image list widget ----------------------------------------------------------

class TestImageListWidget:

    def test_sort_combo_items_store_values_with_display_labels(
            self, main_window):
        # The combo stores the enum value as the item data; the display
        # labels differ from the values for four fields.
        combo = main_window.image_list.sort_by_combo_box
        expected = [(ImageListSortBy.PATH.value, 'Path'),
                    (ImageListSortBy.NAME.value, 'Name'),
                    (ImageListSortBy.MODIFIED_TIME.value, 'Modified'),
                    (ImageListSortBy.CREATED_TIME.value, 'Created'),
                    (ImageListSortBy.FILE_SIZE.value, 'File size'),
                    (ImageListSortBy.RESOLUTION.value, 'Resolution'),
                    (ImageListSortBy.TAG_COUNT.value, 'Tag count'),
                    (ImageListSortBy.TOKEN_COUNT.value, 'Token count'),
                    (ImageListSortBy.DESCRIPTION_LENGTH.value,
                     'Description')]
        assert combo.count() == len(expected)
        for row, (value, label) in enumerate(expected):
            assert combo.itemData(row) == value
            assert combo.itemText(row) == label

    def test_is_default_sort(self, main_window, load_window_images,
                             tmp_path):
        load_window_images(lambda directory: [
            _seed(directory, 'a.png'), _seed(directory, 'b.png')])
        image_list = main_window.image_list
        assert image_list.is_default_sort() is True
        # Not the default field...
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.NAME.value))
        assert image_list.is_default_sort() is False
        # ...or not the default order.
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.PATH.value))
        image_list.toggle_sort_order()
        assert image_list.is_sort_descending is True
        assert image_list.is_default_sort() is False
        assert image_list.sort_order_button.text() == '↓'
        image_list.toggle_sort_order()
        assert image_list.is_sort_descending is False
        assert image_list.is_default_sort() is True
        assert image_list.sort_order_button.text() == '↑'

    def test_sort_order_toggle_persists_and_applies(self, main_window,
                                                    load_window_images,
                                                    tmp_path):
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png')

        load_window_images(populate)
        image_list = main_window.image_list
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.TAG_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['b.png', 'a.png']
        image_list.sort_order_button.click()
        assert (get_settings().value('image_list_sort_order', type=str)
                == 'Descending')
        assert _names(model) == ['a.png', 'b.png']
        assert image_list.sort_order_button.text() == '↓'

    def test_unknown_stored_sort_falls_back_to_path(self, qapp):
        # A stored value the combo has no item for falls back to the first
        # item (like the Find Duplicates dialog's mode combo).
        get_settings().setValue('image_list_sort_by', 'Bogus')
        source = ImageListModel(200, ', ')
        proxy = ProxyImageListModel(source, None, ', ')
        from widgets.image_list import ImageList
        image_list = ImageList(proxy, ', ', 200)
        try:
            assert image_list.sort_by_combo_box.currentData() == 'Path'
            assert image_list.is_default_sort() is True
            assert image_list.is_sort_descending is False
        finally:
            # Destroy the standalone widgets on the GUI thread (the
            # parentless C++ objects must not die in the cyclic GC).
            for obj in (image_list, proxy, source):
                obj.deleteLater()
                QCoreApplication.instance().sendPostedEvents(
                    obj, QEvent.Type.DeferredDelete)

    def test_sort_change_preserves_current_image_and_selection(
            self, main_window, load_window_images, tmp_path):
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png', ['t3', 't4', 't5'])
            _seed(directory, 'c.png', ['t6'])
            _seed(directory, 'd.png')

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        # Current: b (row 1); selection: b + d.
        view.selectionModel().setCurrentIndex(
            proxy.index(1, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(3, 0), QItemSelectionModel.SelectionFlag.Select)
        # Re-sort by tag count (d: 0, c: 1, a: 2, b: 3): the reorder
        # resets the model (the selection would be lost without the
        # restore).
        main_window.image_list.sort_by_combo_box.setCurrentIndex(
            main_window.image_list.sort_by_combo_box.findData(
                ImageListSortBy.TAG_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['d.png', 'c.png', 'a.png', 'b.png']
        # The current image and the whole selection survived, by path...
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'b.png'
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'b.png', 'd.png'}
        # ...and the choice is persisted.
        assert (get_settings().value('image_list_sort_by', type=str)
                == 'Tag count')

    def test_sort_restore_keeps_selection_when_current_not_selected(
            self, main_window, load_window_images, tmp_path):
        # Ctrl+clicking the current row deselects it (the current index
        # stays on that row): the current image is then not part of the
        # selection, and the restore must still bring the selection back —
        # it used to drop the whole selection because it bailed when the
        # current image was not among the selected ones.
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png', ['t3', 't4', 't5'])
            _seed(directory, 'c.png', ['t6'])

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        # Current: b (row 1); selection: a + c (b is not selected).
        view.selectionModel().setCurrentIndex(
            proxy.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(2, 0), QItemSelectionModel.SelectionFlag.Select)
        view.selectionModel().setCurrentIndex(
            proxy.index(1, 0), QItemSelectionModel.SelectionFlag.NoUpdate)
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'a.png', 'c.png'}
        assert view.currentIndex().data(
            Qt.ItemDataRole.UserRole).path.name == 'b.png'
        # Re-sort by tag count (c: 1, a: 2, b: 3): the reorder resets the
        # model (the selection would be lost without the restore).
        main_window.image_list.sort_by_combo_box.setCurrentIndex(
            main_window.image_list.sort_by_combo_box.findData(
                ImageListSortBy.TAG_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # The selection came back (a + c), and the current image (b, not
        # part of it) stayed current.
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'b.png'
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'a.png', 'c.png'}

    def test_sort_restore_without_current_index(self, main_window,
                                                load_window_images, tmp_path):
        # A selection with no current image (the current index was
        # cleared): the restore must still bring the selection back,
        # landing the current index on the topmost restored selected row.
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png', ['t3', 't4', 't5'])
            _seed(directory, 'c.png', ['t6'])

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        # Selection: a + b; no current index.
        view.selectionModel().setCurrentIndex(
            proxy.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(1, 0), QItemSelectionModel.SelectionFlag.Select)
        view.selectionModel().setCurrentIndex(
            QModelIndex(), QItemSelectionModel.SelectionFlag.NoUpdate)
        assert not view.currentIndex().isValid()
        # Re-sort by tag count (c: 1, a: 2, b: 3)...
        main_window.image_list.sort_by_combo_box.setCurrentIndex(
            main_window.image_list.sort_by_combo_box.findData(
                ImageListSortBy.TAG_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # The selection came back...
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'a.png', 'b.png'}
        # ...and the current index landed on the topmost selected row (a,
        # not c, which is not selected).
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'a.png'

    def test_token_sort_restore_skips_rows_hidden_by_filter(
            self, main_window, load_window_images, tmp_path, qtbot):
        # The deferred token sort restores the selection captured when the
        # sort was requested: if a filter change hides one of those rows
        # while the counts are still computing, the restore must skip the
        # hidden row (its source row exists, but the proxy has no visible
        # row to map it to) and still restore the visible ones.
        def populate(directory):
            _seed(directory, 'a.png', ['t1', 't2'])
            _seed(directory, 'b.png', ['t3', 't4', 't5'])
            _seed(directory, 'c.png', ['t6'])

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        image_list = main_window.image_list
        # Current: a; selection: a + c.
        view.selectionModel().setCurrentIndex(
            proxy.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(2, 0), QItemSelectionModel.SelectionFlag.Select)
        # Token count: the counts are not cached yet, so the sort is
        # deferred and the capture (a + c) is kept for the restore...
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.TOKEN_COUNT.value))
        model = main_window.image_list_model
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        # ...then a filter change hides c before the counts arrive. The
        # filter resets the proxy (clearing the view's selection and
        # selecting the first visible row), but the pending capture still
        # holds a + c.
        image_list.filter_line_edit.setText('NOT name:c.png')
        assert proxy.rowCount() == 2
        blocker = qtbot.waitSignal(model.token_sort_ready, timeout=60_000)
        blocker.wait()
        by_count = sorted(model.images,
                          key=lambda image: (
                              model._token_counts[image.path][1],
                              image.path))
        assert _names(model) == [image.path.name for image in by_count]
        # The restore skipped the hidden c and brought the visible
        # selection (a) and the current image (a) back.
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'a.png'
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'a.png'}

    def test_restore_with_no_visible_rows_is_a_noop(self, main_window,
                                                     load_window_images,
                                                     tmp_path):
        # A restore whose rows are all invisible (the selected path is no
        # longer in the model at all, and there is no current image) is a
        # no-op: it selects and currents nothing.
        load_window_images(lambda directory: [
            _seed(directory, 'a.png'), _seed(directory, 'b.png')])
        view = main_window.image_list.list_view
        view.selectionModel().clearSelection()
        view.selectionModel().setCurrentIndex(
            QModelIndex(), QItemSelectionModel.SelectionFlag.NoUpdate)
        main_window.image_list._restore_image_selection(
            None, {tmp_path / 'images' / 'zz.png'})
        assert not view.currentIndex().isValid()
        assert len(view.selectedIndexes()) == 0

    def test_refresh_with_grid_shown_reschedules_variant_group_resync(
            self, main_window, load_window_images, tmp_path):
        # A refresh appends its new rows with a row insertion (not a reset),
        # so the grid survives it: the insertion schedules the deferred
        # variant-group resync, which re-renders the grid from the current
        # selection. (A model reset can no longer schedule it — the reset
        # tears the grid down first.)
        def populate(directory):
            _seed(directory, 'a.png', ['t1'])
            _seed(directory, 'b.png', ['t2'])
            _seed(directory, 'c.png', ['t3'])

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        # Two selected images: the synchronized grid is on.
        view.selectionModel().setCurrentIndex(
            proxy.index(0, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(1, 0), QItemSelectionModel.SelectionFlag.Select)
        assert main_window.image_viewer.is_grid_mode() is True
        # A new file that sorts after every other row: the refresh leaves
        # the default Path/Ascending sort alone, so the row is appended at
        # the end (row insertion, no reset).
        make_image(tmp_path / 'images' / 'z.png')
        main_window.refresh_changed_image_files()
        # Wait for the rows to be applied and for the insertion's scheduled
        # resync to have run (the pending flag is back down).
        _process_until(lambda:
                       main_window.image_list_model.rowCount() == 4
                       and not getattr(main_window,
                                       '_is_variant_group_resync_pending',
                                       False))
        assert main_window.image_viewer.is_grid_mode() is True
        assert len(main_window.image_viewer._grid_proxy_indices) == 2

    def test_token_sort_deferred_restores_selection(self, main_window,
                                                    load_window_images,
                                                    tmp_path, qtbot):
        def populate(directory):
            _seed(directory, 'a.png', ['t1'])
            _seed(directory, 'b.png', ['t2', 't3', 't4'])
            _seed(directory, 'c.png')

        load_window_images(populate)
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        # Current: b; selection: b + c.
        view.selectionModel().setCurrentIndex(
            proxy.index(1, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(2, 0), QItemSelectionModel.SelectionFlag.Select)
        image_list = main_window.image_list
        # Token count: the counts are not cached yet, so the sort is
        # deferred to the background task...
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.TOKEN_COUNT.value))
        model = main_window.image_list_model
        # ...the list is still in scan order...
        assert _names(model) == ['a.png', 'b.png', 'c.png']
        # ...and the selection stands (nothing reset yet).
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'b.png'
        blocker = qtbot.waitSignal(model.token_sort_ready, timeout=60_000)
        blocker.wait()
        # The reorder ran (c: 0 tags, a: 1, b: 3) and the selection came
        # back, by path.
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'b.png'
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'b.png', 'c.png'}
        # The capture was consumed by the restore.
        assert image_list._pending_sort_restore is None

    def test_chained_token_sort_keeps_the_selection(self, main_window,
                                                    load_window_images,
                                                    tmp_path,
                                                    clip_tokenizer):
        # A caption changing while the token-count task computes makes
        # `sort_images` start a second task at the first completion (the
        # changed caption's cached count is stale). That first completion
        # is not the terminal one and must not emit `token_sort_ready`:
        # emitting would let the image list consume its pending selection
        # restore there, and the second task's reorder would then reset
        # the model and clear the view's selection with nothing to restore
        # it from. (A caption landing mid-sort is guaranteed during a
        # captioning run.)
        def populate(directory):
            _seed(directory, 'a.png', ['t1'])
            _seed(directory, 'b.png', ['t2', 't3', 't4'])
            _seed(directory, 'c.png')

        load_window_images(populate)
        model = main_window.image_list_model
        view = main_window.image_list.list_view
        proxy = main_window.proxy_image_list_model
        image_list = main_window.image_list
        # Current: b; selection: b + c.
        view.selectionModel().setCurrentIndex(
            proxy.index(1, 0),
            QItemSelectionModel.SelectionFlag.ClearAndSelect)
        view.selectionModel().select(
            proxy.index(2, 0), QItemSelectionModel.SelectionFlag.Select)

        # A tokenizer whose first call blocks until the test lets it
        # through, so the caption change below lands while the first task
        # is still running (the task computes the counts serially, one
        # tokenizer call per stale caption, in model order).
        gate = threading.Event()
        entered = threading.Event()

        class GatedTokenizer:
            def __init__(self, inner):
                self.inner = inner
                self.calls = 0

            def __call__(self, caption):
                self.calls += 1
                if self.calls == 1:
                    entered.set()
                    gate.wait()
                return self.inner(caption)

        model.set_tokenizer(GatedTokenizer(clip_tokenizer))
        # Token count: the counts are not cached yet, so the sort defers
        # to the background task, which blocks on its first caption...
        image_list.sort_by_combo_box.setCurrentIndex(
            image_list.sort_by_combo_box.findData(
                ImageListSortBy.TOKEN_COUNT.value))
        try:
            assert entered.wait(30), 'the token-count task did not start'
            # ...so change a caption now: its cached count will be stale
            # when the task's counts land, and `sort_images` starts a
            # second task for it. The mutation is in-memory only — the
            # sort machinery reads the tags, nothing else.
            model.images[0].tags = ['x', 'y', 'z', 'w']
        finally:
            gate.set()
        # Wait for the second task's completion: the rows are sorted by
        # token count and the pending restore was consumed by the terminal
        # completion's emission.
        def settled():
            # The cache holds every image only once the completions have
            # been processed (the counts are cached by the completion, on
            # the GUI thread); the restore capture is consumed by the
            # terminal completion's emission.
            if len(model._token_counts) < len(model.images):
                return False
            expected = sorted(model.images,
                              key=lambda image: (
                                  model._token_counts[image.path][1],
                                  image.path))
            return ([image.path for image in model.images]
                    == [image.path for image in expected]
                    and image_list._pending_sort_restore is None)

        _process_until(settled, timeout=60)
        # The reorder ran and the selection came back, by path (the
        # selection first: without the restore the reset left nothing
        # selected and no current index).
        selected = {view.model().index(index.row(), 0).data(
                        Qt.ItemDataRole.UserRole).path.name
                    for index in view.selectedIndexes()}
        assert selected == {'b.png', 'c.png'}
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'b.png'

    def test_load_with_token_sort_restores_selection(self, main_window,
                                                     load_window_images,
                                                     tmp_path, qtbot):
        # The sort is persisted before the load: the load defers it to the
        # background task, which reorders (and resets) the model after the
        # window has selected its pending row — the window arms the image
        # list's restore for exactly that case.
        _set_sort(get_settings(), ImageListSortBy.TOKEN_COUNT.value)

        def populate(directory):
            _seed(directory, 'a.png', ['t1'])
            _seed(directory, 'b.png', ['t2', 't3', 't4'])
            _seed(directory, 'c.png')

        load_window_images(populate)
        model = main_window.image_list_model
        view = main_window.image_list.list_view
        # Right after the load (the task still running), the window's
        # pending row (0, the first in scan order) is current...
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'a.png'
        blocker = qtbot.waitSignal(model.token_sort_ready, timeout=60_000)
        blocker.wait()
        # ...the list is now sorted by token count...
        assert _names(model) == ['c.png', 'a.png', 'b.png']
        # ...and the selection the window made survived the reorder.
        current = view.currentIndex().data(Qt.ItemDataRole.UserRole)
        assert current.path.name == 'a.png'
