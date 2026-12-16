"""
`dialogs/export_images_dialog.py`: the "Move images" option.

After a successful export the originals are removed — recoverably, via the
Recycle Bin — and the main image list is reloaded. The pure model logic (the
symlink fallback of a move export, and which sources a move removes) is
tested in `test_image_export.py`, and the `trash_images` helper (recoverable
delete + shared-caption safety) in `test_image_moves.py`. This file tests the
dialog's wiring: the pre-move confirmation, the per-image "only after
exported" guarantee, the in-place exclusion, the failed-export exclusion, the
reload callback, and the reporting of a failed output-folder listing. A
successful export shows no popup (success is implied unless an image failed),
the Export button is the dialog's default control (not Browse), and the
dialog opens wide enough for its settings to fit (a scrunched window would
truncate a remembered output folder path).
"""
import os
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QMessageBox

from dialogs.export_images_dialog import ExportImagesDialog
from utils.settings import get_settings

from tests.helpers import make_image


@pytest.fixture
def confirm_yes(monkeypatch):
    """Answer the dialog's confirmation and summary boxes with Yes at once.

    `stubbed_dialogs` (autouse) already patches `QMessageBox.exec` to return
    Ok, but the confirmation checks for Yes — so it is re-patched here (and
    the boxes are recorded, so a test can assert a confirmation was shown).
    """
    boxes = []

    def _exec(self):
        boxes.append(self)
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, 'exec', _exec)
    return boxes


@pytest.fixture
def make_export_dialog(qapp):
    """Construct `ExportImagesDialog`s around a loaded model.

    The dialog must die on this (GUI) thread, via the deferred-delete event
    delivered explicitly (the same teardown the Find Duplicates dialog's
    `make_dialog` fixture uses): left to the cyclic GC a parentless C++
    object can be destroyed on a QThreadPool worker thread, where `~QObject`
    takes Qt's connection lock while shiboken re-ensures the GIL — an ABBA
    deadlock with the next test's `QObject::connect`.
    """
    created = []

    def _make(model, reload_callback=None):
        # The default scope (Filtered images) needs the proxy model that
        # `MainWindow` wires up after construction; there is no main window
        # here, so scope the dialog to all images instead.
        get_settings().setValue('export_scope', 'All images')
        dialog = ExportImagesDialog(None, model, reload_callback)
        created.append(dialog)
        return dialog

    yield _make

    for dialog in created:
        dialog.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dialog, QEvent.Type.DeferredDelete)


def _prepare(dialog, output_folder: Path):
    """Scope the dialog to all images and point it at `output_folder`."""
    dialog.scope_combo_box.setCurrentIndex(0)  # 'All images'
    dialog.output_folder_line_edit.setText(str(output_folder))


def test_move_export_trashes_originals_and_reloads(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
        make_image(directory / 'b.png')
    model = load_images(populate)
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    output = tmp_path / 'out'
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()

    # The originals are gone (in the Recycle Bin stub) ...
    assert not (tmp_path / 'images' / 'a.png').exists()
    assert not (tmp_path / 'images' / 'b.png').exists()
    trash_names = {path.name for path in trash_stub.iterdir()}
    assert {'a.png', 'b.png'} <= trash_names
    # ... and replaced by real copies in the output folder.
    assert (output / 'a.png').is_file()
    assert (output / 'b.png').is_file()
    # The directory reload ran once.
    assert len(reloads) == 1


def test_move_off_does_not_trash_or_reload(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    output = tmp_path / 'out'
    _prepare(dialog, output)
    # "Move images" is off by default.
    assert not dialog.move_images_check_box.isChecked()
    dialog.export()
    # The original stays; only a copy is created.
    assert (tmp_path / 'images' / 'a.png').is_file()
    assert (output / 'a.png').is_file()
    assert not any(path.name == 'a.png' for path in trash_stub.iterdir())
    assert len(reloads) == 0


def test_move_export_symlink_source_moves_only_the_link(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        # The real file lives outside the loaded folder; the loaded image is
        # a symlink to it.
        target = tmp_path / 'real' / 'cat.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        make_image(target)
        os.symlink(target, directory / 'cat.png')
    model = load_images(populate)
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    output = tmp_path / 'out'
    _prepare(dialog, output)
    dialog.image_mode_combo_box.setCurrentIndex(1)  # 'Symlink'
    dialog.move_images_check_box.setChecked(True)
    dialog.export()

    # The source symlink is gone (moved to the Recycle Bin) ...
    assert not (tmp_path / 'images' / 'cat.png').exists()
    # ... the target (the data) is untouched, and the exported entry links
    # to it.
    assert (tmp_path / 'real' / 'cat.png').is_file()
    link = output / 'cat.png'
    assert link.is_symlink()
    assert link.resolve() == (tmp_path / 'real' / 'cat.png').resolve()
    assert len(reloads) == 1


def test_move_export_keeps_the_original_of_a_failed_image(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'good.png')
        make_image(directory / 'bad.png')
    model = load_images(populate)
    output = tmp_path / 'out'
    output.mkdir()
    (output / 'bad.png').mkdir()  # a directory blocks 'bad.png'
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()

    # The good image was moved; the failed one's original is kept.
    assert not (tmp_path / 'images' / 'good.png').exists()
    assert (tmp_path / 'images' / 'bad.png').is_file()
    assert (output / 'good.png').is_file()
    assert len(reloads) == 1


def test_move_export_does_not_remove_an_in_place_image(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    # The output folder is the source folder itself.
    output = tmp_path / 'images'
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()
    # Exported in place: the image is the only copy, so it is not removed
    # and nothing is reloaded.
    assert (output / 'a.png').is_file()
    assert not any(path.name == 'a.png' for path in trash_stub.iterdir())
    assert len(reloads) == 0


def test_move_export_does_not_remove_an_in_place_image_reached_through_an_alias(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    # The output folder is the source folder seen through a symlinked
    # directory alias: the destination is the image's own file, spelled
    # differently.
    (tmp_path / 'link').symlink_to(
        tmp_path / 'images', target_is_directory=True)
    output = tmp_path / 'link'
    reloads = []
    dialog = make_export_dialog(model, lambda: reloads.append(None))
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()
    # The only copy is not removed, and nothing is reloaded.
    assert (tmp_path / 'images' / 'a.png').is_file()
    assert not any(path.name == 'a.png' for path in trash_stub.iterdir())
    assert len(reloads) == 0


def test_move_export_confirms_before_moving(
        load_images, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    dialog = make_export_dialog(model, lambda: None)
    output = tmp_path / 'out'
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()
    # A confirmation warning about the move was shown.
    assert any('moved' in (box.text() or '') for box in confirm_yes)


def test_export_listing_failure_is_reported_and_stops(
        load_images, make_export_dialog, tmp_path, monkeypatch):
    # Regression (m10): `plan_export_names` (which lists the output folder
    # first) was called with no error handling — a `PermissionError` from an
    # unreadable output folder escaped the slot with a traceback and no
    # message to the user. It is reported and the export stops.
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    output = tmp_path / 'out'
    dialog = make_export_dialog(model, lambda: None)
    _prepare(dialog, output)

    def _denied(destination):
        raise PermissionError('denied')
    # `plan_export_names` looks the helper up in the `image_export` module
    # globals, so patching the definition site reaches it (the dialog's
    # `plan_export_names` binding is unaffected).
    import models.image_export as image_export_module
    monkeypatch.setattr(image_export_module, 'list_existing_names', _denied)

    criticals = []

    def _critical(parent, title, text):
        criticals.append(text)
        return QMessageBox.StandardButton.Ok
    # `stubbed_dialogs` stubs the static; re-patch it (LIFO) to record.
    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_critical))

    export_calls = []
    import dialogs.export_images_dialog as dialog_module
    monkeypatch.setattr(dialog_module, 'export_images',
                        lambda *args, **kwargs: export_calls.append(None))

    dialog.export()  # must not raise

    assert len(criticals) == 1
    assert 'Could not list the files' in criticals[0]
    assert 'denied' in criticals[0]
    assert not export_calls          # the export itself was never reached
    assert not output.exists()       # ... so the folder was not created


def test_export_button_is_the_default_not_browse(
        load_images, make_export_dialog):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    dialog = make_export_dialog(model)
    # Export (not Browse) is the default button: Enter exports instead of
    # opening the folder picker.
    assert dialog.export_button.isDefault()
    assert not dialog.browse_button.autoDefault()


def test_dialog_opens_wide_enough_for_its_settings(
        load_images, make_export_dialog):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    dialog = make_export_dialog(model)
    # Regression: the dialog opened at its tiny size hint — a scrunched
    # ~345 px-wide window in which a remembered output folder path was
    # truncated to a few characters. The output folder field keeps a
    # 400 px minimum width (the Settings dialog's path-field convention),
    # so the dialog opens wide enough for every setting to fit.
    assert dialog.output_folder_line_edit.minimumWidth() >= 400
    assert dialog.minimumSizeHint().width() >= 500


def test_successful_copy_export_shows_no_popup(
        load_images, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
    model = load_images(populate)
    dialog = make_export_dialog(model, lambda: None)
    output = tmp_path / 'out'
    _prepare(dialog, output)
    # A plain copy (no move, no overrides) needs no confirmation, and a
    # clean export shows no success summary.
    dialog.export()
    assert confirm_yes == []


def test_successful_move_export_shows_no_success_summary(
        load_images, trash_stub, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'a.png')
        make_image(directory / 'b.png')
    model = load_images(populate)
    dialog = make_export_dialog(model, lambda: None)
    output = tmp_path / 'out'
    _prepare(dialog, output)
    dialog.move_images_check_box.setChecked(True)
    dialog.export()
    # Only the pre-move confirmation is shown; the success summary is
    # suppressed (success is implied).
    assert len(confirm_yes) == 1
    assert 'will be moved' in confirm_yes[0].text()
    # The export itself still ran: originals moved, copies written.
    assert not (tmp_path / 'images' / 'a.png').exists()
    assert (output / 'a.png').is_file()


def test_failed_export_shows_the_summary(
        load_images, make_export_dialog, confirm_yes, tmp_path):
    def populate(directory):
        make_image(directory / 'good.png')
        make_image(directory / 'bad.png')
    model = load_images(populate)
    output = tmp_path / 'out'
    output.mkdir()
    (output / 'bad.png').mkdir()  # a directory blocks 'bad.png'
    dialog = make_export_dialog(model, lambda: None)
    _prepare(dialog, output)
    # A failing export still reports the failure (a plain copy here, so the
    # summary is the only box shown).
    dialog.export()
    assert any('failed to export' in (box.text() or '') for box in confirm_yes)
