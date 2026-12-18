"""
The Settings dialog's construction and the llama-server path row: the
settings live in card-style sections (like taggui-plus's settings menu),
so the layout is guarded directly — every section's grid holds at most one
item per cell (`QGridLayout` silently overlaps them, so a misnumbered row
would otherwise construct fine), the sections are grouped in the expected
order, the llama-server row lands next to its label, and the size contract
(resizable within safe minimums) holds — plus the row's persistence. The
dialog is parentless, so it is destroyed on the GUI thread via the deferred
delete, delivered explicitly (the convention the captioner-form fixtures
document).
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent
from PySide6.QtWidgets import QApplication, QLabel, QGridLayout, QWidget

from dialogs.settings_dialog import SettingsDialog


def _section_grids(dialog: SettingsDialog) -> list[QGridLayout]:
    """Every section's settings grid, in order."""
    return [section.grid_layout for section in dialog.sections]


def _row_of(grid: QGridLayout, widget: QWidget) -> int:
    """The row of `grid` that holds `widget` in its value column."""
    for row in range(grid.rowCount()):
        item = grid.itemAtPosition(row, 1)
        if item is not None and item.widget() is widget:
            return row
    raise AssertionError('The grid does not hold the widget.')


def _grid_containing(dialog: SettingsDialog, widget: QWidget) -> QGridLayout:
    """The section grid that holds `widget`."""
    for grid in _section_grids(dialog):
        for row in range(grid.rowCount()):
            item = grid.itemAtPosition(row, 1)
            if item is not None and item.widget() is widget:
                return grid
    raise AssertionError('No section grid holds the widget.')


@pytest.fixture
def make_dialog(qapp):
    created = []

    def _make() -> SettingsDialog:
        dialog = SettingsDialog(None)
        created.append(dialog)
        return dialog

    yield _make
    for dialog in created:
        dialog.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dialog, QEvent.Type.DeferredDelete)


def test_the_dialog_constructs_and_keeps_its_rows(make_dialog):
    # Construction alone does not guard the layout (`QGridLayout` allows
    # two widgets in one cell, silently overlapping them), so the tests
    # below do the real placement checking; this one keeps the known
    # widgets wired.
    dialog = make_dialog()
    assert dialog.llama_server_path_line_edit is not None
    assert dialog.models_directory_line_edit is not None
    assert dialog.storage_backend_combo is not None
    assert dialog.database_location_line_edit is not None


def test_the_settings_are_grouped_into_sections(make_dialog):
    # The sections group the settings by similarity, in this order (the
    # rows move between sections, so the grouping is the contract).
    dialog = make_dialog()
    assert [section.title for section in dialog.sections] == [
        'General', 'Images Pane', 'Multi-Image Preview', 'Tags',
        'Auto-Captioning', 'Storage', 'Thumbnail Cache']


def test_the_dialog_is_resizable_within_safe_minimums(make_dialog):
    # Both dimensions stay resizable: the width down to the content minimum
    # plus scrollbar room (shrinking below it would clip the rows — the
    # horizontal scrollbar is off), the height floored at one section card
    # plus the warning. Edge-dragging and maximizing then agree on what the
    # window can do (a fixed width only blocks the drag, while most window
    # managers ignore the max-size hint when maximizing).
    dialog = make_dialog()
    assert dialog.minimumWidth() == dialog.width()
    assert dialog.maximumWidth() > dialog.width()
    assert dialog.minimumHeight() < dialog.height()
    assert dialog.maximumHeight() > dialog.height()


def _assert_sections_columns_align(dialog: SettingsDialog) -> None:
    """Every section's labels' right edges and values' left edges are equal —
    the sections' columns line up."""
    label_edges: list[int] = []
    value_xs: list[int] = []
    for grid in _section_grids(dialog):
        for row in range(grid.rowCount()):
            label_item = grid.itemAtPosition(row, 0)
            if label_item is not None and label_item.widget() is not None:
                label = label_item.widget()
                label_edges.append(label.x() + label.width())
            value_item = grid.itemAtPosition(row, 1)
            if value_item is None:
                continue
            widget = value_item.widget()
            if widget is not None:
                value_xs.append(widget.x())
            elif value_item.layout() is not None:
                # A nested layout's cell: its first widget marks the
                # column's left edge (the Storage button row).
                first = value_item.layout().itemAt(0)
                if first.widget() is not None:
                    value_xs.append(first.widget().x())
    assert len(set(label_edges)) == 1
    assert len(set(value_xs)) == 1


def test_every_section_aligns_its_columns_at_every_width(make_dialog):
    # Every section's labels' right edges and values' left edges must line up
    # at any width. Two things broke this before: a stretch item inside a
    # nested layout handed QGridLayout the whole extra width for column 1 when
    # the dialog was widened (Storage drifted out), and sections of narrow
    # values grew column 0 further than the sections with the wide (400px)
    # line edits at the default width. Both are fixed by giving every section
    # the same column minimums.
    dialog = make_dialog()
    dialog.show()
    QApplication.processEvents()
    _assert_sections_columns_align(dialog)
    dialog.resize(1500, 900)
    QApplication.processEvents()
    # Guard against a vacuous pass: the resize must have actually taken.
    assert dialog.width() > dialog.minimumWidth() + 200
    _assert_sections_columns_align(dialog)


def test_the_grid_cells_hold_at_most_one_item(make_dialog):
    # The hand-numbered grids: two rows with the same number would
    # double-book a cell (QGridLayout permits it — the widgets overlap
    # and the dialog still constructs), so every section's grid needs a
    # direct guard. `itemAtPosition` returns only one item per cell, so
    # any double-booked cell makes the collected count fall short of the
    # layout's item count.
    dialog = make_dialog()
    for grid in _section_grids(dialog):
        occupied = 0
        for row in range(grid.rowCount()):
            for col in range(grid.columnCount()):
                if grid.itemAtPosition(row, col) is not None:
                    occupied += 1
        assert occupied == grid.count()


def test_the_llama_server_row_lands_in_its_cell(make_dialog):
    dialog = make_dialog()
    grid = _grid_containing(dialog, dialog.llama_server_path_line_edit)
    row = _row_of(grid, dialog.llama_server_path_line_edit)
    label_item = grid.itemAtPosition(row, 0)
    assert label_item is not None
    assert isinstance(label_item.widget(), QLabel)
    assert label_item.widget().text() == 'llama-server binary path'
    assert grid.itemAtPosition(row, 1).widget() \
        is dialog.llama_server_path_line_edit
    # The models directory row shares the section with it.
    assert _grid_containing(dialog, dialog.models_directory_line_edit) is grid


def test_the_llama_server_path_row_persists(make_dialog, settings):
    dialog = make_dialog()
    # Empty by default (the binary is looked up on the PATH).
    assert dialog.llama_server_path_line_edit.text() == ''
    dialog.llama_server_path_line_edit.setText('/opt/llama-server')
    assert settings.value('llama_server_path', type=str) == '/opt/llama-server'
    # The setting is read when a model is loaded — no restart warning is
    # connected to the row (the label stays hidden; `isVisibleTo` because
    # the dialog is not shown).
    assert not dialog.warning_label.isVisibleTo(dialog)


def test_the_llama_server_path_row_reloads_its_stored_value(
        make_dialog, settings):
    settings.setValue('llama_server_path', '/stored/path')
    dialog = make_dialog()
    assert dialog.llama_server_path_line_edit.text() == '/stored/path'


def test_the_insert_space_checkbox_stays_checked_when_disabled(
        make_dialog, settings):
    # Regression (D-B8): with a '\n' separator the insert-space checkbox
    # is disabled but NOT unchecked — a programmatic `setChecked(False)`
    # persists the change (SettingsBigCheckBox persists on stateChanged),
    # so merely opening the dialog with a '\n' separator must not rewrite
    # the user's stored setting (the setting still applies to a '\n'
    # separator: `get_tag_separator` appends the space to any separator).
    settings.setValue('tag_separator', '\n')
    settings.setValue('insert_space_after_tag_separator', True)
    dialog = make_dialog()
    checkbox = dialog.insert_space_after_tag_separator_check_box
    assert not checkbox.isEnabled()
    assert checkbox.isChecked()
    assert settings.value('insert_space_after_tag_separator',
                          type=bool) is True
