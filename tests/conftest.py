"""
Shared fixtures for the TagGUI-Describe test suite (see
`dev_local/testing_plan.md`).

The app is not a package: every import inside `taggui/` is relative to the
`taggui/` directory itself (`from utils.settings import get_settings`), so
that directory must be on `sys.path` before any app module is imported. The
heavy ML libraries (torch, transformers, onnxruntime, llama_cpp) are imported
lazily by the app and must not be loaded by the default test run —
`test_import_isolation.py` protects that invariant.

Isolation model (one hazard at a time):

- `QT_QPA_PLATFORM=offscreen` is set before any PySide6 GUI import.
- `QSettings('taggui', 'taggui')` (a process-global INI) is redirected into
  a session temp directory; every test starts from the cleared defaults.
- The database and the on-disk thumbnail cache live under
  `XDG_DATA_HOME` / `XDG_CACHE_HOME` on Linux, which are pointed at a fresh
  per-test temp directory.
- `models/image_storage.py` keeps process-global state (one reusable sqlite
  connection per worker thread, the batched hash/phash cache buffers); it is
  cleaned after every test so a stale connection to a deleted temp database
  can never leak into the next test.
- Confirmation dialogs and `QFile.moveToTrash` are stubbed, so no test
  blocks on a dialog or touches the user's real Recycle Bin.
"""
import os

# Before any PySide6 import below (or in any test module).
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
TAGGUI_DIR = REPO_ROOT / 'taggui'

if str(TAGGUI_DIR) not in sys.path:
    sys.path.insert(0, str(TAGGUI_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --- Session scope -----------------------------------------------------------

@pytest.fixture(scope='session', autouse=True)
def _qsettings_path(tmp_path_factory):
    """Redirect the process-global QSettings INI into a session temp dir.

    `QSettings.setPath` is a silent no-op in the installed PySide6 (the
    INI stays at the real config location), but Qt resolves the INI
    location from `XDG_CONFIG_HOME` when each QSettings object is
    constructed, so pointing that env var at a session temp dir works.
    No app module constructs a QSettings at import time, so session
    scope (before the first test) is early enough. Without this, every
    test's `clear()`/`sync()` would wipe and rewrite the developer's
    real settings file.
    """
    os.environ['XDG_CONFIG_HOME'] = str(tmp_path_factory.mktemp('qsettings'))
    yield


# --- Function scope (autouse) ------------------------------------------------

@pytest.fixture(autouse=True)
def fresh_settings():
    """Every test starts from the DEFAULT_SETTINGS (a cleared INI)."""
    from PySide6.QtCore import QSettings
    settings = QSettings('taggui', 'taggui')
    settings.clear()
    settings.sync()
    yield
    settings.sync()


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    """Point the platform data/cache locations at a fresh per-test tree.

    On Linux the database default (`get_default_database_path`) honors
    `XDG_DATA_HOME` and the thumbnail cache honors `XDG_CACHE_HOME`; both are
    read at call time, so the monkeypatch is enough. Yields the (not yet
    created) default database path.
    """
    data_home = tmp_path / 'xdg-data'
    cache_home = tmp_path / 'xdg-cache'
    data_home.mkdir()
    cache_home.mkdir()
    monkeypatch.setenv('XDG_DATA_HOME', str(data_home))
    monkeypatch.setenv('XDG_CACHE_HOME', str(cache_home))
    yield data_home / 'taggui-describe' / 'taggui-describe.sqlite3'


@pytest.fixture(autouse=True)
def _storage_globals():
    """Clean the `models.image_storage` process-global state after each test.

    `_reusable_connections` maps worker-thread ids to open sqlite
    connections (keyed by `threading.get_ident`, deliberately not
    `threading.local`); `_hash_cache_pending` / `_phash_pending` are the
    batched cache-row buffers. All of it is derived data, so closing the
    connections and dropping the buffers is always safe (the worst outcome
    is one re-hash).
    """
    import models.image_storage as image_storage
    yield
    with image_storage._reusable_lock:
        connections = list(image_storage._reusable_connections.values())
        image_storage._reusable_connections.clear()
        image_storage._reusable_keys.clear()
    for connection in connections:
        try:
            connection.close()
        except Exception:
            pass
    with image_storage._hash_cache_pending_lock:
        image_storage._hash_cache_pending.clear()
    with image_storage._phash_pending_lock:
        image_storage._phash_pending.clear()


@pytest.fixture(autouse=True)
def stubbed_dialogs(qapp, monkeypatch):
    """Headless tests must never block on a modal dialog.

    An `exec()` on the offscreen platform runs a modal event loop that no
    one can ever answer, so every dialog entry point is stubbed:

    - the app's confirmation wrapper. It is `from`-imported by the model,
      widget and dialog modules, so the name must be patched in every
      module that already imported it (a patch of the definition site alone
      would not reach those bindings);
    - the QMessageBox static helpers;
    - `QMessageBox.exec` (the save-failure error boxes construct one and
      call it directly). Recorded boxes are yielded so a test can assert
      on them.
    """
    from PySide6.QtWidgets import QMessageBox

    import sys

    import utils.utils as app_utils
    reply = QMessageBox.StandardButton.Yes
    confirm_stub = lambda title, question: reply
    monkeypatch.setattr(app_utils, 'get_confirmation_dialog_reply',
                        confirm_stub)
    for module in sys.modules.values():
        if module is None or module is app_utils:
            continue
        top_level = getattr(module, '__name__', '').split('.')[0]
        if top_level not in ('models', 'widgets', 'dialogs', 'utils'):
            continue
        if getattr(module, 'get_confirmation_dialog_reply', None) is not None:
            monkeypatch.setattr(module, 'get_confirmation_dialog_reply',
                                confirm_stub)
    for method_name in ('critical', 'warning', 'information'):
        monkeypatch.setattr(
            QMessageBox, method_name,
            staticmethod(lambda *args, **kwargs:
                         QMessageBox.StandardButton.Ok))
    exec_calls = []

    def _exec(self):
        exec_calls.append(self)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, 'exec', _exec)
    yield exec_calls


# --- Function scope (opt-in) ---------------------------------------------------

@pytest.fixture
def db(isolated_env) -> 'Path':
    """The isolated default database path (`isolated_env` yields it)."""
    return isolated_env


@pytest.fixture(scope='session')
def clip_tokenizer():
    """The bundled CLIP ViT-B/32 tokenizer (the `tokens:` filter and the tag
    editor's counter use it; the `transformers` stack is not involved)."""
    from utils.clip_tokenizer import ClipTokenizer
    return ClipTokenizer(REPO_ROOT / 'clip-vit-base-patch32')


@pytest.fixture
def settings():
    """The isolated QSettings (a fresh instance; the INI is cleared)."""
    from PySide6.QtCore import QSettings
    return QSettings('taggui', 'taggui')


@pytest.fixture
def make_image_list_model(qapp):
    """Build `ImageListModel`s (optionally forcing a storage backend).

    The models are tracked and their background thread pools are shut down
    (bounded, via the app's own exit path) when the test ends, so no worker
    thread outlives the test. The C++ objects are then destroyed on this
    (GUI) thread via the deferred delete, delivered explicitly —
    `processEvents()` never dispatches it in this PySide6 build: without
    this the model (a parentless QAbstractListModel; its three
    QThreadPools are C++ children of it) would die in the cyclic GC, which
    can run on a QThreadPool worker thread, where `~QObject` takes Qt's
    connection lock while shiboken re-ensures the GIL: an ABBA deadlock
    with the next test's `QObject::connect` (the `make_dialog` fixture in
    `test_find_duplicates_dialog.py` documents the full mechanism).
    """
    from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool

    from models.image_list_model import ImageListModel
    from utils.settings import DEFAULT_SETTINGS, get_settings, get_tag_separator

    created = []

    def _make(backend: str | None = None,
              width: int | None = None) -> ImageListModel:
        if backend is not None:
            get_settings().setValue('storage_backend', backend)
        current_settings = get_settings()
        image_width = width or current_settings.value(
            'image_list_image_width',
            defaultValue=DEFAULT_SETTINGS['image_list_image_width'], type=int)
        model = ImageListModel(image_width, get_tag_separator())
        created.append(model)
        return model

    yield _make
    for model in created:
        model.wait_for_pending_work()
        # The global pool runs the tag-name queries and the thumbnail-
        # cache eviction, whose tasks reference the model: no worker may
        # be inside a model task when the C++ object dies.
        QThreadPool.globalInstance().waitForDone(10_000)
        model.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            model, QEvent.Type.DeferredDelete)


@pytest.fixture
def image_list_model(make_image_list_model) -> 'object':
    """A database-mode `ImageListModel` with the isolated settings and DB."""
    return make_image_list_model()


@pytest.fixture
def load_images(image_list_model, tmp_path, qtbot):
    """Load a temp image directory into `image_list_model` and wait for it.

    Usage: `model = load_images(lambda directory: [make_image(directory /
    'a.png'), ...])` — the callable is invoked with the (created, empty)
    directory and populates it before the (fully async) load starts; the
    fixture then pumps the event loop until `directory_loaded` fires.
    """
    def _load(populate, directory: Path | None = None) -> 'object':
        if directory is None:
            directory = tmp_path / 'images'
        directory.mkdir(parents=True, exist_ok=True)
        populate(directory)
        # pytest-qt's `waitSignal` only builds and connects a blocker; the
        # actual wait is `blocker.wait()` (a nested event loop that delivers
        # the worker threads' queued signals).
        blocker = qtbot.waitSignal(image_list_model.directory_loaded,
                                   timeout=120_000)
        image_list_model.load_directory(directory)
        blocker.wait()
        return image_list_model

    return _load


@pytest.fixture
def main_window(qapp):
    """A fully constructed and shown `MainWindow` (no directory loaded).

    The panes' visibility state and keyboard events need a shown top-level
    window, so the fixture shows it (and lets the posted show events be
    delivered).

    Teardown is explicit — the window is deliberately NOT registered with
    `qtbot.add_widget`: its `_close_widgets` teardown `deleteLater()`s the
    widget without draining the event loop, so the window would die on the
    *next* test's event-loop pass, and the workers' queued signals (the
    last `thumbnail_ready` / `names_ready` deliveries, posted before the
    pools drained) could be dispatched into the destroyed window — the
    suite's known mid-event-loop segfault/hang class. Instead, like the
    `make_dialog` fixture in `test_find_duplicates_dialog.py`: drain the
    model's own pools (directory load, thumbnails, saves) and the global
    pool (the tag-name query and the thumbnail-cache eviction task run
    there) so no worker outlives the window, dispatch the still-queued
    worker events *while the window is alive*, then destroy the C++
    objects via the deferred delete on this (GUI) thread — the window's
    parentless models and a running refresh scanner first (they are not
    C++ children of the window, so destroying it would leave them alive
    for the cyclic GC, which can run on a worker thread and deadlock —
    `~QObject` takes Qt's connection lock while shiboken re-ensures the
    GIL, against the next test's `QObject::connect`), then the window
    itself. `processEvents()` never dispatches the deferred-delete event
    in this PySide6 build, so the final delivery is explicit.
    """
    from PySide6.QtCore import QCoreApplication, QEvent, QThreadPool

    from widgets.main_window import MainWindow

    window = MainWindow(qapp)
    window.show()
    QCoreApplication.processEvents()
    yield window
    window.close()
    window.image_list_model.wait_for_pending_work()
    # The image viewer has its own pool (full-resolution and grid-cell
    # loads); it is only drained by the app's about-to-quit hook otherwise,
    # so a test that ends mid-load (a multi-selection's grid, or the
    # current image's decode) would otherwise dispatch the load's queued
    # `loaded` signal after the models and the window are destroyed. A
    # delivered signal can start a further load (the grid re-renders at a
    # different cell size after the close and re-decodes the cells), so
    # drain and dispatch in a bounded loop until the pool stays idle.
    for _ in range(8):
        window.image_viewer._wait_for_pending_work()
        QCoreApplication.processEvents()
        if window.image_viewer._image_load_thread_pool.waitForDone(0):
            break
    QThreadPool.globalInstance().waitForDone(10_000)
    QCoreApplication.processEvents()
    # The models are parentless QObjects owned by the window's wrapper
    # (not C++ children of it), and so is a running refresh scanner:
    # destroy them before the window, so their C++ objects die on this
    # (GUI) thread now instead of in the cyclic GC (see the docstring).
    to_delete = [window.image_list_model, window.proxy_image_list_model,
                 window.tag_counter_model, window.tag_suggestion_model,
                 window.image_tag_list_model]
    if window._refresh_scanner is not None:
        to_delete.append(window._refresh_scanner)
    for obj in to_delete:
        obj.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            obj, QEvent.Type.DeferredDelete)
    window.deleteLater()
    QCoreApplication.instance().sendPostedEvents(
        window, QEvent.Type.DeferredDelete)


@pytest.fixture
def load_window_images(main_window, tmp_path, qtbot):
    """Load a temp image directory into `main_window` and wait for it.

    Usage: `load_window_images(lambda directory: [make_image(directory /
    'a.png'), ...])` — the callable is invoked with the (created, empty)
    directory and populates it before the (fully async) load starts; the
    fixture then pumps the event loop until the load completes (the first
    image is selected, the app's default `select_index=0`).
    """
    def _load(populate, directory: Path | None = None) -> 'object':
        if directory is None:
            directory = tmp_path / 'images'
        directory.mkdir(parents=True, exist_ok=True)
        populate(directory)
        # A nested event loop: the load runs on worker threads and the
        # window's `on_directory_loaded` is a queued GUI-thread slot that
        # runs while `blocker.wait()` spins the loop.
        blocker = qtbot.waitSignal(
            main_window.image_list_model.directory_loaded, timeout=120_000)
        main_window.load_directory(directory)
        blocker.wait()
        return main_window

    return _load


@pytest.fixture
def trash_stub(tmp_path, monkeypatch) -> Path:
    """Stub the app's `QFile` binding: `moveToTrash` renames the file into
    `<tmp>/trash` instead of the user's real Recycle Bin. Yields the trash
    directory.

    A class-level patch of `QFile.moveToTrash` is a silent no-op in this
    PySide6 build (Shiboken's instance lookup of a C++ method never consults
    the Python class dict), so the `QFile` *name* is replaced in every app
    module that imported it — the same pattern `stubbed_dialogs` uses for
    `get_confirmation_dialog_reply`.
    """
    import sys

    trash_dir = tmp_path / 'trash'
    trash_dir.mkdir()

    class _FakeQFile:
        def __init__(self, path):
            self._path = str(path)

        def exists(self) -> bool:
            return os.path.exists(self._path)

        def moveToTrash(self) -> bool:
            if not os.path.exists(self._path):
                return False
            destination = trash_dir / os.path.basename(self._path)
            counter = 1
            while destination.exists():
                destination = trash_dir / \
                    f'{counter}_{os.path.basename(self._path)}'
                counter += 1
            os.replace(self._path, destination)
            return True

    for module in sys.modules.values():
        if module is None:
            continue
        top_level = getattr(module, '__name__', '').split('.')[0]
        if top_level not in ('models', 'widgets', 'dialogs', 'utils'):
            continue
        if getattr(module, 'QFile', None) is not None:
            monkeypatch.setattr(module, 'QFile', _FakeQFile)
    return trash_dir
