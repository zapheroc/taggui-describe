"""
The shared file-move helpers in `widgets/image_list.py`, which the Find
Duplicates dialog and the image context menu both use to act on a set of
images at once:

- `trash_images`: move images (and their caption files) to the Recycle Bin
  (`QFile.moveToTrash`, stubbed by the `trash_stub` fixture). A caption file
  that another *loaded* image still uses is kept; a caption is trashed only
  once no remaining loaded image references it, and only if its image was
  actually deleted.
- `move_images_to_folder`: move images (and their captions) into a folder.
  An existing file is never overwritten (a colliding name gets a numeric
  suffix); an image is never placed next to a caption file it would silently
  adopt; a caption shared by two loaded images is *copied* until the last
  image using it is moved, so the images that stay keep their tags; images
  already in the destination are skipped.
- `ImageListView.copy_selected_images`: the same never-overwrite rules for
  the copy action (numeric suffixes, no image under an existing caption
  stem) — it used to overwrite silently and could strand a caption-less
  image next to a foreign caption.

`widgets.image_list` is light (QtSvg + pyparsing + the filter help dialog):
no ML libraries are imported.
"""
import shutil
import types
from pathlib import Path

from PySide6.QtCore import QItemSelectionModel
from PySide6.QtWidgets import QMessageBox

from models.image_storage import write_caption_file
from utils.settings import get_tag_separator
from widgets.image_list import move_images_to_folder, trash_images

from tests.helpers import make_image


def _image(directory: Path, name: str, tags=(), description='') -> Path:
    """Create an image (and, when `tags`/`description` are given, its
    caption file) under `directory`, returning the image path."""
    path = make_image(directory / name)
    if tags or description:
        write_caption_file(path, list(tags), description, get_tag_separator())
    return path


def _caption(image: Path) -> Path:
    return image.with_suffix('.txt')


def _capture_critical(monkeypatch) -> list:
    """Record the `QMessageBox.critical` calls (the error dialog)."""
    calls = []

    def fake_critical(*args, **kwargs):
        calls.append(args)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(fake_critical))
    return calls


# --- trash_images ------------------------------------------------------------

class TestTrashImages:

    def test_trash_image(self, tmp_path, trash_stub):
        img = _image(tmp_path, 'a.png')
        all_paths = [img]
        deleted = trash_images(None, [img], all_paths)
        assert deleted == [img]
        assert not img.exists()
        assert (trash_stub / 'a.png').exists()

    def test_trash_trashes_caption_when_only_user(self, tmp_path, trash_stub):
        img = _image(tmp_path, 'a.png', ['tag'], 'desc')
        assert _caption(img).exists()
        deleted = trash_images(None, [img], [img])
        assert deleted == [img]
        assert not img.exists()
        assert not _caption(img).exists()
        assert (trash_stub / 'a.txt').exists()

    def test_trash_keeps_caption_still_in_use(self, tmp_path, trash_stub):
        # a.png and a.jpg share the caption a.txt; only a.png is trashed.
        png = _image(tmp_path, 'a.png', ['tag'])
        jpg = _image(tmp_path, 'a.jpg')
        all_paths = [png, jpg]
        deleted = trash_images(None, [png], all_paths)
        assert deleted == [png]
        assert not png.exists()
        assert jpg.exists()
        assert _caption(png).exists()          # kept: a.jpg still uses it

    def test_trash_shared_caption_when_all_users_moved(self, tmp_path,
                                                       trash_stub):
        png = _image(tmp_path, 'a.png', ['tag'])
        jpg = _image(tmp_path, 'a.jpg')
        all_paths = [png, jpg]
        deleted = trash_images(None, [png, jpg], all_paths)
        assert set(deleted) == {png, jpg}
        assert not _caption(png).exists()      # trashed: no user remains
        assert (trash_stub / 'a.txt').exists()

    def test_trash_returns_only_successful(self, tmp_path, trash_stub,
                                           monkeypatch):
        good = _image(tmp_path, 'a.png')
        missing = tmp_path / 'b.png'           # does not exist -> trash fails
        all_paths = [good, missing]
        calls = _capture_critical(monkeypatch)
        deleted = trash_images(None, [good, missing], all_paths)
        assert deleted == [good]
        assert len(calls) == 1                 # a single error dialog
        assert 'Error' in calls[0]

    def test_trash_failed_image_caption_kept(self, tmp_path, trash_stub,
                                             monkeypatch):
        # The image could not be deleted, so its caption must stay.
        missing = tmp_path / 'a.png'
        missing_txt = missing.with_suffix('.txt')
        missing_txt.write_text('tag\n\n', encoding='utf-8')
        calls = _capture_critical(monkeypatch)
        deleted = trash_images(None, [missing], [missing])
        assert deleted == []
        assert missing_txt.exists()            # caption is not orphaned
        assert len(calls) == 1

    def test_trash_one_dialog_for_many_failures(self, tmp_path, trash_stub,
                                                monkeypatch):
        missing1 = tmp_path / 'a.png'
        missing2 = tmp_path / 'b.png'
        calls = _capture_critical(monkeypatch)
        trash_images(None, [missing1, missing2], [missing1, missing2])
        assert len(calls) == 1                 # one dialog, not one per image

    def test_trash_no_dialog_on_success(self, tmp_path, trash_stub,
                                        monkeypatch):
        img = _image(tmp_path, 'a.png')
        calls = _capture_critical(monkeypatch)
        trash_images(None, [img], [img])
        assert calls == []

    def test_trash_multiple_images(self, tmp_path, trash_stub):
        a = _image(tmp_path, 'a.png')
        b = _image(tmp_path, 'b.png')
        c = _image(tmp_path, 'c.png')
        all_paths = [a, b, c]
        deleted = trash_images(None, [a, b, c], all_paths)
        assert set(deleted) == {a, b, c}
        assert not a.exists() and not b.exists() and not c.exists()

    def test_trash_empty_list(self, tmp_path, trash_stub, monkeypatch):
        calls = _capture_critical(monkeypatch)
        assert trash_images(None, [], []) == []
        assert calls == []

    def test_trash_only_trashes_requested_images(self, tmp_path, trash_stub):
        a = _image(tmp_path, 'a.png')
        b = _image(tmp_path, 'b.png')
        all_paths = [a, b]
        deleted = trash_images(None, [b], all_paths)
        assert deleted == [b]
        assert a.exists()                      # the non-requested image stays
        assert not b.exists()

    def test_trash_captions_of_unrelated_images(self, tmp_path, trash_stub):
        a = _image(tmp_path, 'a.png', ['ta'])
        b = _image(tmp_path, 'b.png', ['tb'])
        all_paths = [a, b]
        deleted = trash_images(None, [a], all_paths)
        assert deleted == [a]
        assert not _caption(a).exists()        # a's caption trashed
        assert _caption(b).exists()            # b's caption untouched


# --- move_images_to_folder ---------------------------------------------------

class TestMoveImagesToFolder:

    def _dest(self, tmp_path: Path) -> Path:
        destination = tmp_path / 'dest'
        destination.mkdir()
        return destination

    def test_move_image(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'a.png')
        destination = self._dest(tmp_path)
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'a.png')]
        assert not img.exists()
        assert (destination / 'a.png').exists()

    def test_move_caption_when_only_user(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'a.png', ['tag'], 'desc')
        destination = self._dest(tmp_path)
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'a.png')]
        assert (destination / 'a.png').exists()
        assert (destination / 'a.txt').exists()
        assert not _caption(img).exists()      # the source caption was moved

    def test_move_skips_already_in_destination(self, tmp_path):
        destination = self._dest(tmp_path)
        img = _image(destination, 'a.png')
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == []
        assert img.exists()

    def test_move_all_already_in_destination(self, tmp_path):
        destination = self._dest(tmp_path)
        a = _image(destination, 'a.png')
        b = _image(destination, 'b.png')
        moved = move_images_to_folder(None, [a, b], destination, [a, b])
        assert moved == []

    def test_move_name_collision_gets_suffix(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'cat.png')
        source_bytes = img.read_bytes()
        destination = self._dest(tmp_path)
        pre_existing = destination / 'cat.png'
        pre_existing.write_bytes(b'pre-existing')
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'cat_1.png')]
        assert (destination / 'cat_1.png').read_bytes() == source_bytes
        # The pre-existing file is never overwritten.
        assert (destination / 'cat.png').read_bytes() == b'pre-existing'

    def test_move_batch_same_name_sequential_suffixes(self, tmp_path):
        src1 = tmp_path / 'sub1'
        src2 = tmp_path / 'sub2'
        a = _image(src1, 'cat.png')
        b = _image(src2, 'cat.png')
        destination = self._dest(tmp_path)
        moved = move_images_to_folder(None, [a, b], destination, [a, b])
        assert moved == [(a, destination / 'cat.png'),
                         (b, destination / 'cat_1.png')]
        assert (destination / 'cat.png').exists()
        assert (destination / 'cat_1.png').exists()

    def test_move_caption_not_adopted_from_destination(self, tmp_path):
        # The destination already has cat.txt; the moved cat.png must not
        # silently adopt it, so it is renamed instead.
        src = tmp_path / 'src'
        img = _image(src, 'cat.png')
        destination = self._dest(tmp_path)
        (destination / 'cat.txt').write_text('other\n\n', encoding='utf-8')
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'cat_1.png')]
        assert (destination / 'cat_1.png').exists()
        assert not (destination / 'cat.png').exists()
        assert (destination / 'cat.txt').exists()  # the pre-existing caption

    def test_move_batch_cross_folder_same_stem_distinct_captions(self, tmp_path):
        # Regression (M2): cat.png (folder 1) and cat.jpg (folder 2), each
        # with its OWN caption file. Pre-fix, the second image was planned
        # under the first's stem (`cat.jpg` next to `cat.png`) and its
        # caption write only failed AFTER the image had already been moved,
        # stranding it in the destination without its tags. It must be
        # renamed instead (the batch's written caption stems are forbidden
        # exactly like the destination's pre-existing ones).
        src1 = tmp_path / 'src1'
        src2 = tmp_path / 'src2'
        png = _image(src1, 'cat.png', ['from one'])
        jpg = _image(src2, 'cat.jpg', ['from two'])
        destination = self._dest(tmp_path)
        all_paths = [png, jpg]
        moved = move_images_to_folder(None, [png, jpg], destination, all_paths)
        assert moved == [(png, destination / 'cat.png'),
                         (jpg, destination / 'cat_1.jpg')]
        assert (destination / 'cat.png').exists()
        assert (destination / 'cat_1.jpg').exists()
        # Each caption landed next to its own image — nothing stranded.
        assert (destination / 'cat.txt').exists()
        assert (destination / 'cat_1.txt').exists()
        assert 'from one' in (destination / 'cat.txt').read_text()
        assert 'from two' in (destination / 'cat_1.txt').read_text()
        # Each caption was its only user, so both source files were moved.
        assert not _caption(png).exists()
        assert not _caption(jpg).exists()

    def test_move_caption_follows_renamed_image(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'cat.png', ['tag'])
        destination = self._dest(tmp_path)
        (destination / 'cat.png').write_bytes(b'pre-existing')
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'cat_1.png')]
        # The caption follows the (renamed) image, not the old name.
        assert (destination / 'cat_1.txt').exists()
        assert not (destination / 'cat.txt').exists()
        assert not _caption(img).exists()

    def test_move_shared_caption_copied_until_last(self, tmp_path):
        # a.png and a.jpg share a.txt; both are moved, so the caption ends up
        # once in the destination and the source copy is removed.
        src = tmp_path / 'src'
        png = _image(src, 'a.png', ['shared'])
        jpg = _image(src, 'a.jpg')
        destination = self._dest(tmp_path)
        all_paths = [png, jpg]
        moved = move_images_to_folder(None, [png, jpg], destination, all_paths)
        assert set(moved) == {(png, destination / 'a.png'),
                              (jpg, destination / 'a.jpg')}
        assert (destination / 'a.txt').exists()
        assert not _caption(png).exists()       # source caption removed

    def test_move_shared_caption_copied_when_one_stays(self, tmp_path):
        # Only a.png is moved; a.jpg stays, so the caption is COPIED (both the
        # destination and the staying image keep their own copy).
        src = tmp_path / 'src'
        png = _image(src, 'a.png', ['shared'])
        jpg = _image(src, 'a.jpg')
        destination = self._dest(tmp_path)
        all_paths = [png, jpg]
        moved = move_images_to_folder(None, [png], destination, all_paths)
        assert moved == [(png, destination / 'a.png')]
        assert (destination / 'a.txt').exists()
        assert _caption(png).exists()           # the staying image keeps its
        assert (destination / 'a.jpg').exists() is False

    def test_move_returns_source_destination_pairs(self, tmp_path):
        src = tmp_path / 'src'
        a = _image(src, 'a.png')
        b = _image(src, 'b.png')
        destination = self._dest(tmp_path)
        moved = move_images_to_folder(None, [a, b], destination, [a, b])
        assert moved == [(a, destination / 'a.png'),
                         (b, destination / 'b.png')]
        for source, dest in moved:
            assert not source.exists()
            assert dest.exists()

    def test_move_no_dialog_on_success(self, tmp_path, monkeypatch):
        src = tmp_path / 'src'
        img = _image(src, 'a.png')
        destination = self._dest(tmp_path)
        calls = _capture_critical(monkeypatch)
        move_images_to_folder(None, [img], destination, [img])
        assert calls == []

    def test_move_error_dialog_on_failure(self, tmp_path, monkeypatch):
        src = tmp_path / 'src'
        a = _image(src, 'a.png')
        b = _image(src, 'b.png')
        destination = self._dest(tmp_path)
        calls = _capture_critical(monkeypatch)
        real_move = shutil.move

        def fake_move(source, destination_, *args, **kwargs):
            if str(source).endswith('b.png'):
                raise OSError('simulated failure')
            return real_move(source, destination_, *args, **kwargs)

        monkeypatch.setattr(shutil, 'move', fake_move)
        moved = move_images_to_folder(None, [a, b], destination,
                                      [a, b])
        assert moved == [(a, destination / 'a.png')]  # only the good one
        assert b.exists()                              # the failed one stays
        assert len(calls) == 1
        assert 'Error' in calls[0]

    def test_move_failed_image_caption_kept(self, tmp_path, monkeypatch):
        # If the image cannot be moved, its caption must not be touched.
        src = tmp_path / 'src'
        img = _image(src, 'a.png', ['tag'])
        destination = self._dest(tmp_path)
        calls = _capture_critical(monkeypatch)
        real_move = shutil.move

        def fake_move(source, destination_, *args, **kwargs):
            raise OSError('simulated failure')

        monkeypatch.setattr(shutil, 'move', fake_move)
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == []
        assert img.exists()
        assert _caption(img).exists()              # the caption is kept
        assert len(calls) == 1

    def test_move_only_moves_requested_images(self, tmp_path):
        src = tmp_path / 'src'
        a = _image(src, 'a.png')
        b = _image(src, 'b.png')
        destination = self._dest(tmp_path)
        all_paths = [a, b]
        moved = move_images_to_folder(None, [a], destination, all_paths)
        assert moved == [(a, destination / 'a.png')]
        assert b.exists()                          # the non-requested image

    def test_move_empty_list(self, tmp_path, monkeypatch):
        destination = self._dest(tmp_path)
        calls = _capture_critical(monkeypatch)
        assert move_images_to_folder(None, [], destination, []) == []
        assert calls == []

    def test_move_image_into_nested_destination(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'a.png')
        destination = tmp_path / 'deep' / 'nested' / 'dest'
        destination.mkdir(parents=True)
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'a.png')]
        assert (destination / 'a.png').exists()

    def test_move_multiple_distinct_names(self, tmp_path):
        src = tmp_path / 'src'
        a = _image(src, 'a.png', ['ta'])
        b = _image(src, 'b.png', ['tb'])
        destination = self._dest(tmp_path)
        all_paths = [a, b]
        moved = move_images_to_folder(None, [a, b], destination, all_paths)
        assert set(moved) == {(a, destination / 'a.png'),
                              (b, destination / 'b.png')}
        assert (destination / 'a.txt').exists()
        assert (destination / 'b.txt').exists()

    def test_move_case_insensitive_collision(self, tmp_path):
        # A case difference is still a collision (casefolded names).
        src = tmp_path / 'src'
        img = _image(src, 'cat.png')
        destination = self._dest(tmp_path)
        (destination / 'CAT.PNG').write_bytes(b'upper')
        moved = move_images_to_folder(None, [img], destination, [img])
        assert moved == [(img, destination / 'cat_1.png')]
        assert (destination / 'cat_1.png').exists()

    def test_move_unrelated_destination_files_untouched(self, tmp_path):
        src = tmp_path / 'src'
        img = _image(src, 'a.png')
        destination = self._dest(tmp_path)
        other = destination / 'keep.txt'
        other.write_text('keep\n\n', encoding='utf-8')
        move_images_to_folder(None, [img], destination, [img])
        assert (destination / 'a.png').exists()
        assert other.read_text(encoding='utf-8') == 'keep\n\n'


# --- The image list's "Move Images to Folder..." action (item 22) -------------

class TestMoveSelectedImagesAction:
    """`ImageListView.move_selected_images` (the Images pane context-menu
    action).

    Regression (item 22): the action moved each image with a per-image
    `Path.replace` loop, which silently overwrote existing destination
    files, broke a caption shared by two loaded images (the first image
    `replace`d it away from the second), and failed across drives. It now
    routes to `move_images_to_folder` (never-overwrite renaming,
    shared-caption safety, cross-drive moves, one summary dialog) and
    passes the *full* loaded path set (shared-caption safety needs it),
    not just the selection.
    """

    def _make_view(self, source, qtbot):
        from models.proxy_image_list_model import ProxyImageListModel
        from widgets.image_list import ImageListView
        proxy = ProxyImageListModel(source, None, ', ')
        view = ImageListView(None, proxy, ', ', 100)
        qtbot.addWidget(view)
        return view, proxy

    def _select(self, view, proxy, rows):
        selection = view.selectionModel()
        for row in rows:
            selection.select(proxy.index(row, 0),
                             QItemSelectionModel.SelectionFlag.Select)

    def _fake_file_dialog(self, monkeypatch, destination: Path):
        import widgets.image_list as image_list_module
        # The module's `from ... import QFileDialog` binding (patching
        # `QtWidgets.QFileDialog` alone would be invisible to it).
        monkeypatch.setattr(
            image_list_module, 'QFileDialog',
            types.SimpleNamespace(getExistingDirectory=(
                lambda *args, **kwargs: str(destination))))

    def test_routes_through_the_shared_helper(self, image_list_model,
                                              load_images, qtbot, tmp_path,
                                              monkeypatch):
        import widgets.image_list as image_list_module

        directory = tmp_path / 'images'
        load_images(lambda d: [
            make_image(d / 'a.png'),
            make_image(d / 'b.jpg'),
            make_image(d / 'c.png'),
        ], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0, 1])
        destination = tmp_path / 'moved'
        destination.mkdir()
        self._fake_file_dialog(monkeypatch, destination)
        real_helper = image_list_module.move_images_to_folder
        recorded = []

        def spy(parent, image_paths, dest, all_image_paths):
            recorded.append((parent, list(image_paths), dest,
                             list(all_image_paths)))
            return real_helper(parent, image_paths, dest, all_image_paths)

        monkeypatch.setattr(image_list_module, 'move_images_to_folder', spy)
        reloaded = []
        view.directory_reload_requested.connect(lambda: reloaded.append(1))

        view.move_selected_images()

        assert reloaded == [1]
        (parent, image_paths, dest, all_paths), = recorded
        assert parent is view
        assert image_paths == [directory / 'a.png', directory / 'b.jpg']
        assert dest == destination
        # The helper must see ALL loaded paths (shared-caption safety),
        # not just the selection.
        assert sorted(all_paths) == sorted(
            [directory / 'a.png', directory / 'b.jpg', directory / 'c.png'])
        assert (destination / 'a.png').is_file()
        assert (destination / 'b.jpg').is_file()
        assert (directory / 'c.png').is_file()

    def test_existing_destination_file_is_never_overwritten(self,
                                                            image_list_model,
                                                            load_images,
                                                            qtbot, tmp_path,
                                                            monkeypatch):
        directory = tmp_path / 'images'
        load_images(lambda d: [make_image(d / 'a.png')], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0])
        destination = tmp_path / 'moved'
        # A different image already at the destination under the same name:
        # the old per-image `Path.replace` loop silently replaced it.
        existing = make_image(destination / 'a.png')
        existing_bytes = existing.read_bytes()
        self._fake_file_dialog(monkeypatch, destination)
        reloaded = []
        view.directory_reload_requested.connect(lambda: reloaded.append(1))

        view.move_selected_images()

        assert (destination / 'a.png').read_bytes() == existing_bytes
        assert (destination / 'a_1.png').is_file()
        assert reloaded == [1]


# --- The image list's "Copy Images to Folder..." action (W-A B2) --------------

class TestCopySelectedImagesAction:
    """`ImageListView.copy_selected_images` (the Images pane context-menu
    action).

    Regression (W-A B2): the action copied each image with a plain
    `shutil.copy` into the destination, which silently overwrote an
    existing same-named destination file, and copied the caption only when
    the image had one — an image without a caption could land next to a
    same-named foreign caption and silently adopt it on the next load, and
    an image with a caption could overwrite the foreign one. It now
    applies the move/export paths' never-overwrite rules: a colliding name
    gets a numeric suffix, and no image is planned under a name whose
    caption file already exists in the destination.
    """

    def _make_view(self, source, qtbot):
        from models.proxy_image_list_model import ProxyImageListModel
        from widgets.image_list import ImageListView
        proxy = ProxyImageListModel(source, None, ', ')
        view = ImageListView(None, proxy, ', ', 100)
        qtbot.addWidget(view)
        return view, proxy

    def _select(self, view, proxy, rows):
        selection = view.selectionModel()
        for row in rows:
            selection.select(proxy.index(row, 0),
                             QItemSelectionModel.SelectionFlag.Select)

    def _fake_file_dialog(self, monkeypatch, destination: Path):
        import widgets.image_list as image_list_module
        # The module's `from ... import QFileDialog` binding (patching
        # `QtWidgets.QFileDialog` alone would be invisible to it).
        monkeypatch.setattr(
            image_list_module, 'QFileDialog',
            types.SimpleNamespace(getExistingDirectory=(
                lambda *args, **kwargs: str(destination))))

    def test_copy_writes_the_image_and_its_caption(self, image_list_model,
                                                  load_images, qtbot, tmp_path,
                                                  monkeypatch):
        directory = tmp_path / 'images'
        source = _image(directory, 'a.png', ['tag'])
        load_images(lambda d: [source], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0])
        destination = tmp_path / 'copied'
        destination.mkdir()
        self._fake_file_dialog(monkeypatch, destination)

        view.copy_selected_images()

        assert (destination / 'a.png').is_file()
        assert (destination / 'a.txt').is_file()
        # The source stays put (copy, not move).
        assert source.is_file()

    def test_copy_never_overwrites_a_colliding_name(self, image_list_model,
                                                   load_images, qtbot,
                                                   tmp_path, monkeypatch):
        directory = tmp_path / 'images'
        source = _image(directory, 'a.png', ['tag'])
        load_images(lambda d: [source], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0])
        destination = tmp_path / 'copied'
        destination.mkdir()
        # A different image (with its own caption) already at the
        # destination under the same name: the old plain `shutil.copy`
        # silently replaced both files.
        existing = make_image(destination / 'a.png')
        existing_bytes = existing.read_bytes()
        (destination / 'a.txt').write_text('foreign\n\n', encoding='utf-8')
        self._fake_file_dialog(monkeypatch, destination)

        view.copy_selected_images()

        assert (destination / 'a.png').read_bytes() == existing_bytes
        assert (destination / 'a.txt').read_text(encoding='utf-8') == \
            'foreign\n\n'
        assert (destination / 'a_1.png').is_file()
        assert (destination / 'a_1.txt').is_file()

    def test_copy_without_a_caption_is_not_planned_next_to_a_foreign_one(
            self, image_list_model, load_images, qtbot, tmp_path, monkeypatch):
        directory = tmp_path / 'images'
        # An image with NO caption file.
        source = make_image(directory / 'a.png')
        load_images(lambda d: [source], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0])
        destination = tmp_path / 'copied'
        destination.mkdir()
        # Only an orphan caption at the destination: the old code copied
        # the image under the same name, stranding it next to a foreign
        # caption it would silently adopt on the next load.
        foreign = destination / 'a.txt'
        foreign.write_text('foreign\n\n', encoding='utf-8')
        self._fake_file_dialog(monkeypatch, destination)

        view.copy_selected_images()

        assert foreign.read_text(encoding='utf-8') == 'foreign\n\n'
        assert (destination / 'a_1.png').is_file()
        assert not (destination / 'a_1.txt').exists()

    def test_batch_names_do_not_collide_within_the_batch(self, image_list_model,
                                                         load_images, qtbot,
                                                         tmp_path, monkeypatch):
        directory = tmp_path / 'images'
        first = _image(directory, 'a.png', ['tag'])
        # `a.jpg` and `a.png` share the caption file `a.txt` (the
        # `with_suffix` convention) — the only way two batch images plan
        # under the same stem. Rows sort by path: `a.jpg` is row 0.
        second = make_image(directory / 'a.jpg')
        load_images(lambda d: [first, second], directory)
        view, proxy = self._make_view(image_list_model, qtbot)
        self._select(view, proxy, [0, 1])
        destination = tmp_path / 'copied'
        destination.mkdir()
        self._fake_file_dialog(monkeypatch, destination)

        view.copy_selected_images()

        # The first image (`a.jpg`) copies the shared caption and claims
        # the 'a' stem; the second (`a.png`) must not be planned under it
        # (its caption write would land on top of the first's file), so it
        # gets its own stem and its own copy of the caption.
        assert (destination / 'a.jpg').is_file()
        assert (destination / 'a.txt').is_file()
        assert (destination / 'a_1.png').is_file()
        assert (destination / 'a_1.txt').is_file()
