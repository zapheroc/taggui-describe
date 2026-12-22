"""
`dialogs/write_text_files_dialog.py`: the Write Text Files tool's wiring.

The pure model logic (the caption text per content choice, the skip rules,
the overwrite detection, the per-image failure collection) is tested in
`test_image_export.py`. This file tests the dialog: the scope/content
combo plumbing, the pre-write overwrite confirmation (shown when a text
file already exists at a planned target; declined writes nothing), the
empty-scope info popup, the failure summary, the all-skipped report, and
the silent success (a clean export closes straight away).
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QDialog, QMessageBox

from dialogs.write_text_files_dialog import WriteTextFilesDialog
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
def make_write_dialog(qapp):
    """Construct `WriteTextFilesDialog`s around a loaded model.

    The dialog must die on this (GUI) thread, via the deferred-delete event
    delivered explicitly (the same teardown the Export Images dialog's
    `make_export_dialog` fixture uses): left to the cyclic GC a parentless
    C++ object can be destroyed on a QThreadPool worker thread, where
    `~QObject` takes Qt's connection lock while shiboken re-ensures the GIL
    — an ABBA deadlock with the next test's `QObject::connect`.
    """
    created = []

    def _make(model):
        # The default scope (Filtered images) needs the proxy model that
        # `MainWindow` wires up after construction; there is no main window
        # here, so scope the dialog to all images instead.
        get_settings().setValue('text_export_scope', 'All images')
        dialog = WriteTextFilesDialog(None, model)
        created.append(dialog)
        return dialog

    yield _make

    for dialog in created:
        dialog.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dialog, QEvent.Type.DeferredDelete)


def test_export_writes_text_files_next_to_the_images(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')
        make_image(dir / 'b.png')

    model = load_images(populate)
    model.images[0].tags = ['cat', 'dog']
    model.images[1].description = 'a description'
    dialog = make_write_dialog(model)
    dialog.export()
    # The default content ('Tags and description'): the standard caption
    # format, next to each image (the model's tag separator is ', ').
    assert (directory / 'a.txt').read_text() == 'cat, dog\n\n'
    assert (directory / 'b.txt').read_text() == '\n\na description'
    # The image files themselves are untouched.
    assert (directory / 'a.png').is_file()
    assert (directory / 'b.png').is_file()


def test_content_choice_limits_what_is_written(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')

    model = load_images(populate)
    model.images[0].tags = ['cat']
    model.images[0].description = 'a cat'
    dialog = make_write_dialog(model)
    # Tags only.
    dialog.content_combo_box.setCurrentIndex(1)  # 'Tags only'
    dialog.export()
    assert (directory / 'a.txt').read_text() == 'cat'
    # Description only.
    dialog.content_combo_box.setCurrentIndex(2)  # 'Description only'
    dialog.export()
    assert (directory / 'a.txt').read_text() == 'a cat'
    # Both (back to the default).
    dialog.content_combo_box.setCurrentIndex(0)  # 'Tags and description'
    dialog.export()
    assert (directory / 'a.txt').read_text() == 'cat\n\na cat'


def test_existing_text_files_are_confirmed_before_overwriting(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')
        (dir / 'a.txt').write_text('old content')

    model = load_images(populate)
    model.images[0].tags = ['cat']
    dialog = make_write_dialog(model)
    dialog.content_combo_box.setCurrentIndex(1)  # 'Tags only'
    dialog.export()
    # The confirmation warned about the existing file, and Yes replaced it.
    assert len(confirm_yes) == 1
    assert str(directory / 'a.txt') in confirm_yes[0].text()
    assert (directory / 'a.txt').read_text() == 'cat'


def test_declined_confirmation_writes_nothing(
        load_images, make_write_dialog, monkeypatch, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')
        (dir / 'a.txt').write_text('old content')

    model = load_images(populate)
    model.images[0].tags = ['cat']
    dialog = make_write_dialog(model)

    def refuse(self):
        return QMessageBox.StandardButton.No

    monkeypatch.setattr(QMessageBox, 'exec', refuse)
    dialog.export()
    assert (directory / 'a.txt').read_text() == 'old content'
    # The dialog stays open (it was not accepted).
    assert dialog.result() != QDialog.DialogCode.Accepted


def test_empty_scope_shows_an_info_popup(
        load_images, make_write_dialog, monkeypatch):
    model = load_images(lambda directory: [])
    dialog = make_write_dialog(model)
    infos = []

    def _information(parent, title, text):
        infos.append(text)
        return QMessageBox.StandardButton.Ok

    # `stubbed_dialogs` stubs the static; re-patch it (LIFO) to record.
    monkeypatch.setattr(QMessageBox, 'information',
                        staticmethod(_information))
    dialog.export()
    assert len(infos) == 1
    assert 'no images in the full dataset' in infos[0]


def test_failed_write_shows_the_summary(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')
        make_image(dir / 'b.png')

    model = load_images(populate)
    model.images[0].tags = ['a']
    model.images[1].tags = ['b']
    # A directory blocks 'b.txt' after the load (before it, the load would
    # try to read it as a caption file).
    (directory / 'b.txt').mkdir()
    dialog = make_write_dialog(model)
    dialog.export()
    # The existing 'b.txt' triggered the overwrite confirmation ...
    assert any('b.txt' in (box.text() or '') for box in confirm_yes)
    # ... and the failure is reported (the summary is the only other box).
    assert any('failed to write' in (box.text() or '') for box in confirm_yes)
    # The good image was still written.
    assert (directory / 'a.txt').read_text() == 'a\n\n'


def test_same_stem_images_collide_and_are_reported(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')
        make_image(dir / 'a.jpg')

    model = load_images(populate)
    model.images[0].tags = ['cat']
    model.images[1].tags = ['dog']
    dialog = make_write_dialog(model)
    dialog.export()
    # Both images plan the same a.txt: neither is written (no arbitrary
    # winner) and the collision is reported as a failure.
    assert not (directory / 'a.txt').exists()
    assert (directory / 'a.png').is_file()
    assert (directory / 'a.jpg').is_file()
    assert any('failed to write' in (box.text() or '') for box in confirm_yes)


def test_an_all_skipped_export_reports_the_skip(
        load_images, make_write_dialog, confirm_yes):
    def populate(dir):
        make_image(dir / 'a.png')

    model = load_images(populate)
    # The image has no tags and no description: with the default content
    # ('Tags and description') nothing is planned, so nothing is written —
    # and the export is reported instead of closing silently.
    dialog = make_write_dialog(model)
    dialog.export()
    assert len(confirm_yes) == 1  # no overwrite confirmation
    text = confirm_yes[0].text() or ''
    assert 'Wrote 0 text files' in text
    assert 'had no tags or a description' in text


def test_successful_export_shows_no_popup_and_closes(
        load_images, make_write_dialog, confirm_yes, tmp_path):
    directory = tmp_path / 'images'

    def populate(dir):
        make_image(dir / 'a.png')

    model = load_images(populate)
    model.images[0].tags = ['cat']
    dialog = make_write_dialog(model)
    # No existing file → no confirmation; a clean export shows no summary.
    dialog.export()
    assert confirm_yes == []
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert (directory / 'a.txt').read_text() == 'cat\n\n'


def test_export_button_counts_the_scope_images(
        load_images, make_write_dialog):
    def populate(dir):
        make_image(dir / 'a.png')
        make_image(dir / 'b.png')

    model = load_images(populate)
    dialog = make_write_dialog(model)
    assert dialog.export_button.text() == 'Export 2 images'