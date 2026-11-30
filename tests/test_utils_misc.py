"""
`utils/utils.py`: the small shared helpers (resource paths, pluralization,
the confirmation dialog).
"""
import sys
from pathlib import Path

from PySide6.QtWidgets import QMessageBox

import utils.utils as app_utils
# Imported at module level: conftest's autouse `stubbed_dialogs` monkeypatches
# `app_utils.get_confirmation_dialog_reply` later, so this reference is the
# real function.
from utils.utils import (ConfirmationDialog, get_confirmation_dialog_reply,
                         get_resource_path, list_with_and, pluralize)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_get_resource_path_outside_a_bundle(monkeypatch):
    # Unbundled, the base is the repo root (three levels above utils.py).
    monkeypatch.delattr(sys, '_MEIPASS', raising=False)
    resource = get_resource_path(Path('clip-vit-base-patch32'))
    assert resource == (REPO_ROOT / 'clip-vit-base-patch32').resolve()
    # The bundled tokenizer really is there.
    assert (resource / 'tokenizer.json').is_file()


def test_get_resource_path_inside_a_bundle(tmp_path, monkeypatch):
    # PyInstaller sets `sys._MEIPASS` to the temp dir the bundle unpacks
    # into; resources must be resolved under it.
    fake_meipass = tmp_path / 'meipass'
    (fake_meipass / 'clip-vit-base-patch32').mkdir(parents=True)
    # `sys._MEIPASS` does not exist outside a bundle.
    monkeypatch.setattr(sys, '_MEIPASS', str(fake_meipass), raising=False)
    resource = get_resource_path(Path('clip-vit-base-patch32'))
    assert resource == (fake_meipass / 'clip-vit-base-patch32').resolve()


def test_pluralize():
    assert pluralize('image', 1) == 'image'
    assert pluralize('image', 2) == 'images'
    assert pluralize('image', 0) == 'images'


def test_list_with_and():
    assert list_with_and(['a']) == 'a'
    assert list_with_and(['a', 'b']) == 'a and b'
    assert list_with_and(['a', 'b', 'c']) == 'a, b, and c'


def test_confirmation_dialog_is_question_with_yes_and_cancel(qapp, monkeypatch):
    captured = {}

    def fake_exec(self):
        captured['title'] = self.windowTitle()
        captured['text'] = self.text()
        captured['icon'] = self.icon()
        captured['buttons'] = int(self.standardButtons())
        # `defaultButton()` is a non-owning wrapper (the button is destroyed
        # with the dialog): compare it with the dialog's own Yes button while
        # the dialog is still alive, and store the result as a bool.
        captured['default_is_yes'] = (
            self.defaultButton() == self.button(QMessageBox.StandardButton.Yes))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(ConfirmationDialog, 'exec', fake_exec)
    reply = get_confirmation_dialog_reply('The Title', 'Are you sure?')

    assert reply is QMessageBox.StandardButton.Cancel
    assert captured['title'] == 'The Title'
    assert captured['text'] == 'Are you sure?'
    assert captured['icon'] == QMessageBox.Icon.Question
    assert captured['buttons'] == int(
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
    assert captured['default_is_yes'] is True
