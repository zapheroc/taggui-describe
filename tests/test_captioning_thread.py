"""
`CaptioningThread.run_captioning` against a duck-typed fake manager (the
`ensure_model` / `caption` / `is_alive` interface):

- the console is cleared *before* the (possibly long) model load
- the per-image loop order and the payload (`path`, `tags`, `description`)
- `caption_generated` payloads per `caption_position` (cross-checked
  against `add_caption_to_tags` / `add_caption_to_description`)
- `progress_bar_update_requested` only for multi-image runs
- the error paths: a per-image error skips the image (the worker is still
  alive), a dead worker stops the whole run, and a dead worker *with*
  `is_canceled` set is a clean stop (a cancel is never an error)
- `run()` wraps unexpected exceptions in `is_error`

The thread body is driven directly (`run_captioning()`), so no second
thread and no event loop are needed.
"""
from pathlib import Path

import pytest
from PySide6.QtCore import QAbstractListModel, QObject, Qt

from auto_captioning.captioning_thread import CaptioningThread
from utils.enums import CaptionPosition
from utils.image import Image


def _image(name: str, tags: list[str], description: str) -> Image:
    return Image(path=Path(f'/x/{name}'), dimensions=(1, 1), tags=list(tags),
                 description=description)


def _images() -> list[Image]:
    return [_image('a.png', ['a'], 'd1'), _image('b.png', ['b'], 'd2')]


def _settings(position: CaptionPosition =
              CaptionPosition.BEFORE_FIRST_TAG) -> dict:
    return {
        'model_id': 'owner/model',
        'prompt': '',
        'caption_position': position,
        'device': 'CPU',
        'gpu_index': 0,
        'load_in_4_bit': False,
        'remove_tag_separators': True,
        'generation_parameters': {},
        'wd_tagger_settings': {},
    }


class _FakeImageModel(QAbstractListModel):
    """Duck for `ImageListModel`: the thread only ever calls
    `data(index, Qt.ItemDataRole.UserRole)`. A real `QAbstractListModel`
    because PySide6 exposes no public `QModelIndex` constructor — the
    thread's indices must come from a model's `index()`."""

    def __init__(self, images: list[Image]):
        super().__init__()
        self.images = images

    def rowCount(self, parent=None) -> int:
        return len(self.images)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        return self.images[index.row()]


class _FakeManager:
    def __init__(self):
        self.ensure_calls = []
        self.caption_calls = []
        self.alive = True
        self.ensure_result = True
        self.load_error = None
        self.ensure_raises = None
        self.ensure_log = None
        self.captions = {}          # path -> (caption, console_output)
        self.caption_errors = {}    # path -> RuntimeError message
        self.on_caption = None      # hook: called with the payload

    def ensure_model(self, caption_settings, models_directory_path,
                     tag_separator, log, on_load_error):
        self.ensure_calls.append((caption_settings, models_directory_path,
                                  tag_separator))
        if self.ensure_raises is not None:
            raise self.ensure_raises
        if self.ensure_log is not None:
            log(self.ensure_log)
        if self.load_error is not None:
            on_load_error(self.load_error)
            return False
        return self.ensure_result

    def is_alive(self):
        return self.alive

    def caption(self, payload, log):
        self.caption_calls.append(dict(payload))
        if self.on_caption is not None:
            self.on_caption(payload)
        if payload['path'] in self.caption_errors:
            raise RuntimeError(self.caption_errors[payload['path']])
        return self.captions.get(payload['path'], ('a caption', None))


def _thread(images: list[Image], manager: _FakeManager,
            settings: dict | None = None) -> CaptioningThread:
    parent = QObject()
    parent.model_manager = manager
    model = _FakeImageModel(images)
    thread = CaptioningThread(
        parent, model,
        [model.index(row, 0) for row in range(len(images))],
        settings or _settings(), ', ', Path('/models'))
    # Keep a Python reference to the C++ parent: dropping it would delete
    # the QObject (and with it the QThread's C++ object) mid-test.
    thread._test_parent = parent
    return thread


# --- the per-image loop ------------------------------------------------------------


class TestRunCaptioning:

    def test_console_is_cleared_before_the_model_load(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        events = []
        thread.clear_console_text_edit_requested.connect(
            lambda: events.append('clear'))
        real_ensure = manager.ensure_model

        def ensure(*args, **kwargs):
            events.append('ensure')
            return real_ensure(*args, **kwargs)

        manager.ensure_model = ensure
        thread.run_captioning()
        assert events[0] == 'clear'
        assert events.index('clear') < events.index('ensure')

    def test_the_payload_carries_path_tags_and_description(self, qapp):
        manager = _FakeManager()
        images = _images()
        thread = _thread(images, manager)
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        assert manager.caption_calls == [
            {'path': '/x/a.png', 'tags': ['a'], 'description': 'd1'},
            {'path': '/x/b.png', 'tags': ['b'], 'description': 'd2'},
        ]
        # The tags list is a copy: later edits to the image never alias the
        # payload that was already sent to the worker.
        assert manager.caption_calls[0]['tags'] is not images[0].tags
        assert len(generated) == 2
        assert [entry[0] for entry in generated] == [0, 1]

    def test_default_caption_and_console_output(self, qapp):
        # The fake answers with ('a caption', None) for unknown paths; the
        # None console output is replaced by the caption itself for the
        # console print (pinned by the payload the thread computes).
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        # The signal is typed `Signal(QModelIndex, str, list)`: a `None`
        # description is delivered as `''` (the C++ `QString` conversion).
        # The app's handler branches on truthiness, so the two are
        # equivalent to it.
        assert generated == [
            (0, '', ['a caption', 'a']),
            (1, '', ['a caption', 'b']),
        ]

    def test_caption_positions(self, qapp):
        cases = {
            # position -> (expected description, expected tags). The `''`
            # is the `None` a tag position produces, after the typed
            # signal's str conversion (see test_default_caption...).
            CaptionPosition.BEFORE_FIRST_TAG: ('', ['cap', 'a']),
            CaptionPosition.AFTER_LAST_TAG: ('', ['a', 'cap']),
            CaptionPosition.OVERWRITE_FIRST_TAG: ('', ['cap']),
            CaptionPosition.OVERWRITE_ALL_TAGS: ('', ['cap']),
            CaptionPosition.BEFORE_DESCRIPTION: ('cap d1', ['a']),
            CaptionPosition.AFTER_DESCRIPTION: ('d1 cap', ['a']),
            CaptionPosition.OVERWRITE_DESCRIPTION: ('cap', ['a']),
        }
        for position, (description, tags) in cases.items():
            manager = _FakeManager()
            manager.captions = {'/x/a.png': ('cap', 'console')}
            thread = _thread([_image('a.png', ['a'], 'd1')], manager,
                             _settings(position))
            generated = []
            thread.caption_generated.connect(
                lambda index, description, tags:
                generated.append((description, tags)))
            thread.run_captioning()
            assert generated == [(description, tags)], position

    def test_do_not_add_still_captions_but_emits_nothing(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager,
                         _settings(CaptionPosition.DO_NOT_ADD))
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        # Both images were captioned by the worker...
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png', '/x/b.png']
        # ...but nothing was applied to the model.
        assert generated == []

    def test_progress_only_for_multi_image_runs(self, qapp):
        manager = _FakeManager()
        thread = _thread(_images(), manager)
        progress = []
        thread.progress_bar_update_requested.connect(progress.append)
        thread.run_captioning()
        assert progress == [1, 2]

        manager = _FakeManager()
        thread = _thread(_images()[:1], manager)
        progress = []
        thread.progress_bar_update_requested.connect(progress.append)
        thread.run_captioning()
        assert progress == []

    def test_worker_logs_reach_the_console_signal(self, qapp):
        manager = _FakeManager()
        manager.ensure_log = 'loading the model'
        thread = _thread(_images(), manager)
        output = []
        thread.text_outputted.connect(output.append)
        thread.run_captioning()
        assert 'loading the model' in output


# --- the error paths ----------------------------------------------------------------


class TestErrorPaths:

    def test_a_per_image_error_skips_the_image(self, qapp):
        manager = _FakeManager()
        manager.caption_errors = {'/x/a.png': 'the caption blew up'}
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        # The worker is still alive: the run continues with the next image.
        assert thread.is_error is False
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png', '/x/b.png']
        assert generated == [(1, '', ['a caption', 'b'])]

    def test_a_dead_worker_stops_the_run_with_an_error(self, qapp):
        manager = _FakeManager()
        manager.alive = False
        manager.caption_errors = {'/x/a.png': 'the worker died'}
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        assert thread.is_error is True
        # The run stopped at the first image.
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png']
        assert generated == []

    def test_a_dead_worker_after_a_cancel_is_a_clean_stop(self, qapp):
        # `ModelSubprocessManager.cancel()` terminates the worker to stop
        # an in-flight generation: the resulting process death is the
        # expected outcome of a cancel, not an error.
        manager = _FakeManager()
        manager.alive = False
        manager.caption_errors = {'/x/a.png': 'the worker died'}
        thread = _thread(_images(), manager)
        thread.is_canceled = True
        thread.run_captioning()
        assert thread.is_error is False

    def test_cancelling_between_images_stops_the_run(self, qapp):
        manager = _FakeManager()

        def cancel_on_first_caption(payload):
            thread.is_canceled = True

        manager.on_caption = cancel_on_first_caption
        thread = _thread(_images(), manager)
        generated = []
        thread.caption_generated.connect(
            lambda index, description, tags:
            generated.append((index.row(), description, tags)))
        thread.run_captioning()
        assert thread.is_error is False
        assert [call['path'] for call in manager.caption_calls] == [
            '/x/a.png']
        assert [entry[0] for entry in generated] == [0]

    def test_a_failed_load_sets_the_error_flag(self, qapp):
        manager = _FakeManager()
        manager.load_error = 'the model could not be loaded'
        thread = _thread(_images(), manager)
        thread.run_captioning()
        assert thread.is_error is True
        assert manager.caption_calls == []

    def test_a_failed_load_after_a_cancel_is_a_clean_stop(self, qapp):
        # Canceling while the model is still loading terminates the worker
        # in the middle of the load: also a clean stop.
        manager = _FakeManager()
        manager.load_error = 'the model could not be loaded'
        thread = _thread(_images(), manager)
        thread.is_canceled = True
        thread.run_captioning()
        assert thread.is_error is False
        assert manager.caption_calls == []

    def test_an_unexpected_exception_sets_the_error_and_reraises(self, qapp):
        manager = _FakeManager()
        manager.ensure_raises = ValueError('kaboom')
        thread = _thread(_images(), manager)
        with pytest.raises(ValueError, match='kaboom'):
            thread.run()
        assert thread.is_error is True
