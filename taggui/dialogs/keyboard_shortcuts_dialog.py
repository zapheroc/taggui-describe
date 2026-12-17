"""The Keyboard Shortcuts bindings page (Settings -> Keyboard shortcuts ->
Configure...).

One row per binding from the central catalog (`utils/shortcut_manager.py`):
an editable list of key sequences (one `QKeySequenceEdit` per binding, so an
action can have several), its default, and per-row Reset / Clear buttons.
"Reset All to Defaults" asks for confirmation first — it replaces every custom
binding in the form. Nothing is persisted until Save: the dialog hands its
values to the caller (the main window), which gives them to the
`ShortcutManager`, so the bindings apply live and survive restarts.
"""
from collections import Counter

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QGridLayout,
                               QHBoxLayout, QKeySequenceEdit, QLabel,
                               QMessageBox, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from utils.shortcut_manager import ShortcutSpec, normalize_shortcut_sequences
from utils.utils import get_confirmation_dialog_reply


class ShortcutEditList(QWidget):
    """An editable list of key sequences for a single action.

    Shows one ``QKeySequenceEdit`` per binding plus an "Add binding" button, so
    an action can have more than one shortcut (for example both Alt+F and
    Ctrl+F focusing the same box). Each editor captures a single chord, so the
    entries are independent alternatives rather than one multi-step chord.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(2)
        self.rows_container = QWidget()
        self.rows_layout = QVBoxLayout(self.rows_container)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setSpacing(2)
        outer_layout.addWidget(self.rows_container)
        self.add_button = QPushButton('+ Add binding')
        self.add_button.setAutoDefault(False)
        self.add_button.clicked.connect(lambda: self._add_edit())
        outer_layout.addWidget(self.add_button, 0,
                               Qt.AlignmentFlag.AlignLeft)
        # Each entry is a (row_widget, key_sequence_edit) tuple.
        self.edits: list[tuple[QWidget, QKeySequenceEdit]] = []

    def _add_edit(self, key_sequence: QKeySequence | None = None
                  ) -> QKeySequenceEdit:
        row_widget = QWidget()
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)
        key_sequence_edit = QKeySequenceEdit()
        # Restrict each editor to a single chord so entries stay independent
        # alternatives instead of a multi-step chord like "Ctrl+F, Alt+F".
        if hasattr(key_sequence_edit, 'setMaximumSequenceLength'):
            key_sequence_edit.setMaximumSequenceLength(1)
        if key_sequence is not None:
            key_sequence_edit.setKeySequence(key_sequence)
        remove_button = QPushButton('\u2715')
        remove_button.setAutoDefault(False)
        remove_button.setFixedWidth(28)
        remove_button.clicked.connect(
            lambda: self._remove_edit(row_widget, key_sequence_edit))
        row_layout.addWidget(key_sequence_edit, 1)
        row_layout.addWidget(remove_button, 0)
        self.rows_layout.addWidget(row_widget)
        self.edits.append((row_widget, key_sequence_edit))
        return key_sequence_edit

    def _remove_edit(self, row_widget: QWidget,
                     key_sequence_edit: QKeySequenceEdit):
        self.edits = [(widget, edit) for widget, edit in self.edits
                      if edit is not key_sequence_edit]
        self.rows_layout.removeWidget(row_widget)
        row_widget.deleteLater()
        # Always keep at least one (possibly empty) editor visible.
        if not self.edits:
            self._add_edit()

    def set_key_sequences(self, sequences: list[str]):
        for row_widget, _ in self.edits:
            self.rows_layout.removeWidget(row_widget)
            row_widget.deleteLater()
        self.edits = []
        if not sequences:
            self._add_edit()
            return
        for sequence in sequences:
            self._add_edit(QKeySequence(sequence))

    def key_sequences(self) -> list[str]:
        sequences = []
        for _, key_sequence_edit in self.edits:
            text = key_sequence_edit.keySequence().toString(
                QKeySequence.SequenceFormat.NativeText).strip()
            if text and text not in sequences:
                sequences.append(text)
        return sequences


class KeyboardShortcutsDialog(QDialog):
    def __init__(self, parent,
                 shortcut_specs: list[ShortcutSpec],
                 configured_shortcuts: dict[str, object]):
        super().__init__(parent)
        self.shortcut_specs = shortcut_specs
        self.edit_by_shortcut_id: dict[str, ShortcutEditList] = {}
        # Kept so the per-row buttons can be driven programmatically (tests)
        # without hunting through the grid layout.
        self.reset_button_by_id: dict[str, QPushButton] = {}
        self.clear_button_by_id: dict[str, QPushButton] = {}
        self.setWindowTitle('Keyboard Shortcuts')
        self.setMinimumWidth(700)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)

        grid_container = QWidget()
        grid_layout = QGridLayout(grid_container)
        grid_layout.setColumnStretch(1, 1)
        grid_layout.addWidget(QLabel('Action'), 0, 0,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('Shortcut'), 0, 1,
                              Qt.AlignmentFlag.AlignLeft)
        grid_layout.addWidget(QLabel('Default'), 0, 2,
                              Qt.AlignmentFlag.AlignLeft)

        for row, spec in enumerate(shortcut_specs, start=1):
            action_label = QLabel(spec.label)
            shortcut_edit = ShortcutEditList()
            default_sequences = normalize_shortcut_sequences(spec.defaults)
            if spec.id in configured_shortcuts:
                initial_sequences = normalize_shortcut_sequences(
                    configured_shortcuts[spec.id])
            else:
                initial_sequences = default_sequences
            shortcut_edit.set_key_sequences(initial_sequences)
            default_label = QLabel(', '.join(default_sequences) or '(None)')
            reset_button = QPushButton('Reset')
            reset_button.setAutoDefault(False)
            clear_button = QPushButton('Clear')
            clear_button.setAutoDefault(False)
            reset_button.clicked.connect(
                lambda _, edit=shortcut_edit, sequences=default_sequences:
                edit.set_key_sequences(sequences))
            clear_button.clicked.connect(
                lambda _, edit=shortcut_edit: edit.set_key_sequences([]))
            grid_layout.addWidget(action_label, row, 0,
                                  Qt.AlignmentFlag.AlignTop)
            grid_layout.addWidget(shortcut_edit, row, 1)
            grid_layout.addWidget(default_label, row, 2,
                                  Qt.AlignmentFlag.AlignTop)
            grid_layout.addWidget(reset_button, row, 3,
                                  Qt.AlignmentFlag.AlignTop)
            grid_layout.addWidget(clear_button, row, 4,
                                  Qt.AlignmentFlag.AlignTop)
            self.edit_by_shortcut_id[spec.id] = shortcut_edit
            self.reset_button_by_id[spec.id] = reset_button
            self.clear_button_by_id[spec.id] = clear_button

        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setWidget(grid_container)
        layout.addWidget(scroll_area)

        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel)
        reset_all_button = QPushButton('Reset All to Defaults')
        reset_all_button.setAutoDefault(False)
        button_box.addButton(reset_all_button,
                             QDialogButtonBox.ButtonRole.ResetRole)
        button_box.accepted.connect(self.save_shortcuts)
        button_box.rejected.connect(self.reject)
        reset_all_button.clicked.connect(self.reset_all_shortcuts)
        layout.addWidget(button_box)

    def reset_all_shortcuts(self):
        """Restore every row to its defaults — behind a confirmation popup,
        because the reset replaces every custom binding in the form (nothing
        is persisted until Save)."""
        reply = get_confirmation_dialog_reply(
            title='Reset All Shortcuts',
            question='Reset all keyboard shortcuts to their defaults?\n\n'
                     'Every custom binding in this dialog will be replaced.')
        if reply != QMessageBox.StandardButton.Yes:
            return
        for spec in self.shortcut_specs:
            self.edit_by_shortcut_id[spec.id].set_key_sequences(
                normalize_shortcut_sequences(spec.defaults))

    def get_shortcut_values(self) -> dict[str, list[str]]:
        return {spec.id: self.edit_by_shortcut_id[spec.id].key_sequences()
                for spec in self.shortcut_specs}

    def save_shortcuts(self):
        shortcut_by_id = self.get_shortcut_values()
        all_sequences = [sequence for sequences in shortcut_by_id.values()
                         for sequence in sequences]
        duplicate_shortcuts = [sequence for sequence, count
                               in Counter(all_sequences).items() if count > 1]
        if duplicate_shortcuts:
            duplicates_text = ', '.join(sorted(duplicate_shortcuts))
            QMessageBox.critical(
                self, 'Duplicate Shortcuts',
                f'Duplicate shortcut(s): {duplicates_text}')
            return
        self.shortcut_by_id = shortcut_by_id
        self.accept()
