"""
Images-pane selection regressions.

**Shift-click anchor re-sync** — Qt extends a shift-click from the view's
private anchor (`currentSelectionStartIndex`, no Python API), re-syncing it
only when `currentChanged` fires with a command lacking the Current flag. A
re-map of the rows that leaves the current row where it is (a filter change
selecting the same row number) fires no currentChanged at all — the
selection model treats an unchanged index as a no-op — so the anchor kept
pointing at the pre-re-map row, which is a different image after the re-map.
The next shift-click then ranged from that stale anchor and selected a
different set of images ("sometimes more or less"). `ImageListView` now
re-syncs the anchor to the current image whenever the rows change
structurally (deferred to the next event loop turn, after the change's own
restore has settled the new current image).

**Current image left unselected by a row removal** — when the removed row
was the current image's (removing a tag that is part of the active filter
makes the image stop matching it), Qt moves the current index to a neighbour
and clears the selection: the new current image is not highlighted and the
focus stays in the pane the edit happened in. The view now re-selects the
current image after a row removal (deferred, so the change's own restore
wins) and returns the focus to the list. The out-of-bounds `image_index`
restore (filter cleared) is clamped to the last image instead of clearing
the current index.
"""
import pytest
from PySide6.QtCore import QCoreApplication, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from tests.helpers import make_image

N_IMAGES = 10


# --- Local helpers ------------------------------------------------------------

def _flush_events(times: int = 5) -> None:
    """Spin the event loop a few times so the deferred anchor re-sync
    (`QTimer.singleShot(0, ...)`) and the queued worker signals land."""
    for _ in range(times):
        QCoreApplication.processEvents()


@pytest.fixture
def loaded_window(load_window_images, tmp_path):
    def populate(directory):
        for i in range(N_IMAGES):
            make_image(directory / f'img_{i:02d}.png')
    window = load_window_images(populate)
    _flush_events()
    window.image_list.list_view.setFocus()
    return window


@pytest.fixture
def tagged_window(load_window_images, tmp_path):
    """Images 0, 2, 4, 6, 8 carry the 'cat' tag (5 of the 10)."""
    def populate(directory):
        for i in range(N_IMAGES):
            make_image(directory / f'img_{i:02d}.png')
    window = load_window_images(populate)
    _flush_events()
    for i in (0, 2, 4, 6, 8):
        image = window.image_list_model.images[i]
        image.tags = ['cat']
        window.image_list_model.write_image_tags_to_disk(image)
    # The All Tags pane reads the tag counter; recount so 'cat' is listed.
    window.tag_counter_model.count_tags(window.image_list_model.images)
    _flush_events()
    window.image_list.list_view.setFocus()
    return window


def _selected_rows(window) -> list[int]:
    view = window.image_list.list_view
    return sorted(index.row() for index in view.selectedIndexes())


def _current_row(window) -> int:
    return window.image_list_selection_model.currentIndex().row()


def _current_image_path(window):
    """The path of the current image (by path, not row: a re-map moves
    rows under the same image)."""
    current = window.image_list_selection_model.currentIndex()
    image = window.proxy_image_list_model.data(current,
                                               Qt.ItemDataRole.UserRole)
    return image.path if image is not None else None


def _click(window, row, modifiers=Qt.KeyboardModifier.NoModifier):
    """A real mouse click on the view's viewport at `row`'s center."""
    view = window.image_list.list_view
    proxy = window.proxy_image_list_model
    index = proxy.index(row, 0)
    assert index.isValid(), f'row {row} does not exist'
    view.scrollTo(index, view.ScrollHint.EnsureVisible)
    _flush_events()
    rect = view.visualRect(index)
    assert rect.isValid() and not rect.isEmpty(), f'row {row} not visible'
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton,
                     modifiers, rect.center())
    _flush_events()


# --- The stale-anchor regressions ----------------------------------------------

def test_shift_click_after_filter_change_anchors_to_current(tagged_window):
    """A filter change that leaves the current row where it is must re-sync
    the shift-click anchor: the next shift-click ranges from the current
    image, not from the stale pre-filter row (which now holds another
    image)."""
    window = tagged_window
    # anchor=4, current=0, selection 0..4.
    _click(window, 4)
    _click(window, 0, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [0, 1, 2, 3, 4]
    # img_00 is filtered row 0 as well, so the current row does not move
    # and no currentChanged fires for the app's re-selection of it.
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    assert _selected_rows(window) == [0]
    assert _current_row(window) == 0
    # Stale anchor would range from the pre-filter row 4 (now img_08)
    # instead of the current row 0.
    _click(window, 2, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [0, 1, 2]
    assert _current_row(window) == 2


def test_shift_arrow_extension_after_filter_change_anchors_to_current(
        tagged_window):
    """The keyboard extension uses the same anchor: Shift+Down after the
    filter change extends from the current image, not the stale row."""
    window = tagged_window
    _click(window, 4)
    _click(window, 0, Qt.KeyboardModifier.ShiftModifier)
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    view = window.image_list.list_view
    QTest.keyClick(view, Qt.Key.Key_Down, Qt.KeyboardModifier.ShiftModifier)
    _flush_events()
    assert _selected_rows(window) == [0, 1]
    assert _current_row(window) == 1


def test_shift_click_after_filter_cleared_anchors_to_current(tagged_window):
    """Clearing the filter restores the saved unfiltered index; when that
    row is where the current index already is, no currentChanged fires and
    the anchor must be re-synced by the row re-map instead."""
    window = tagged_window
    # Unfiltered: click row 2 (saves image_index=2), then filter.
    _click(window, 2)
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    assert _current_row(window) == 0
    # Filtered: click row 4 (img_08), then shift-click row 2 (img_04):
    # anchor=4 (the filtered row), current=2, selection {2,3,4}.
    _click(window, 4)
    _click(window, 2, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [2, 3, 4]
    assert _current_row(window) == 2
    # Clear the filter: the saved image_index is 2, the same row the
    # current index is already on — no currentChanged, and the old anchor
    # (filtered row 4 = img_08) now resolves to a different image.
    window.image_list.filter_line_edit.setText('')
    _flush_events()
    assert _current_row(window) == 2
    _click(window, 3, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [2, 3]
    assert _current_row(window) == 3


# --- Standard flows the wiring must not change ---------------------------------

def test_repeated_shift_clicks_keep_standard_semantics(loaded_window):
    """Without a row re-map in between, the shift-click behavior is plain
    Qt: each shift-click ranges from the anchor (the last plain-clicked
    row) and replaces the live selection."""
    window = loaded_window
    _click(window, 7)
    _click(window, 3, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [3, 4, 5, 6, 7]
    _click(window, 9, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [7, 8, 9]
    assert _current_row(window) == 9


def test_shift_click_after_sort_restore(loaded_window):
    """A sort resets the model and restores the current image and selection
    by path; the next shift-click ranges from the restored current image."""
    window = loaded_window
    # Descending tag counts: sorting by Tag count (ascending) reverses the
    # order, so every image moves and the restore moves the current index.
    for i, image in enumerate(window.image_list_model.images):
        image.tags = ['t'] * (N_IMAGES - i)
        window.image_list_model.write_image_tags_to_disk(image)
    _flush_events()
    _click(window, 3)
    _click(window, 6, Qt.KeyboardModifier.ControlModifier)
    assert _selected_rows(window) == [3, 6]
    window.image_list.sort_by_combo_box.setCurrentText('Tag count')
    _flush_events()
    # The rows reversed; the selection and current image follow by path.
    assert _selected_rows(window) == [3, 6]
    assert _current_row(window) == 3
    _click(window, 8, Qt.KeyboardModifier.ShiftModifier)
    assert _selected_rows(window) == [3, 4, 5, 6, 7, 8]
    assert _current_row(window) == 8


# --- Row removal leaving the current image unselected (issue 2) -------------

def _select_tag_in_list(window, tag_list, row):
    tag_list.selectionModel().setCurrentIndex(
        window.image_tags_editor.image_tag_list_model.index(row, 0),
        tag_list.selectionModel().SelectionFlag.ClearAndSelect)
    _flush_events()


def test_tag_editor_delete_of_filter_tag_reselects_current_and_focuses_list(
        tagged_window):
    """Removing a tag that is part of the active filter makes the current
    image stop matching it: its row is removed, Qt moves the current index
    to a neighbour and clears the selection — the view re-selects that
    image (highlighted again) and returns the focus to the list."""
    window = tagged_window
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    _click(window, 2)  # img_04 — the current image carries 'cat'
    assert _selected_rows(window) == [2]
    assert _current_image_path(window).name == 'img_04.png'
    tag_list = window.image_tags_editor.image_tags_list
    tag_list.setFocus()
    assert window.image_tags_editor.image_tag_list_model.stringList() == ['cat']
    _select_tag_in_list(window, tag_list, 0)
    QTest.keyClick(tag_list, Qt.Key.Key_Delete)
    _flush_events()
    # img_04 left the filtered view; the current image moved to a
    # neighbour, is selected (highlighted) again, and the focus is back
    # in the image list.
    assert _selected_rows(window) == [_current_row(window)]
    assert _current_row(window) >= 0
    assert _current_image_path(window).name != 'img_04.png'
    assert QApplication.focusWidget() is window.image_list.list_view


def test_tag_editor_delete_of_non_filter_tag_leaves_image_list_untouched(
        tagged_window):
    """Removing a tag the filter does not reference removes no row: the
    image list keeps its selection and the focus stays in the tag list
    (the normal delete-more-tags flow is not disturbed)."""
    window = tagged_window
    image = window.image_list_model.images[4]  # img_04 = filtered row 2
    image.tags = ['cat', 'dog']
    window.image_list_model.write_image_tags_to_disk(image)
    _flush_events()
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    _click(window, 2)
    assert _selected_rows(window) == [2]
    tag_list = window.image_tags_editor.image_tags_list
    tag_list.setFocus()
    assert window.image_tags_editor.image_tag_list_model.stringList() \
        == ['cat', 'dog']
    _select_tag_in_list(window, tag_list, 1)  # 'dog'
    QTest.keyClick(tag_list, Qt.Key.Key_Delete)
    _flush_events()
    # The image still matches the filter: no row was removed, so nothing
    # about the image list state changed.
    assert _selected_rows(window) == [2]
    assert _current_row(window) == 2
    assert QApplication.focusWidget() is tag_list


def test_all_tags_delete_restores_the_selection(tagged_window):
    """Deleting a filter tag from the All Tags pane removes every matching
    row; the pane clears the filter and the app re-selects the previously
    selected image — the row-removal fixup must not interfere with that
    restore (its selection is non-empty by then)."""
    window = tagged_window
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    _click(window, 2)
    assert _current_image_path(window).name == 'img_04.png'
    all_tags_list = window.all_tags_editor.all_tags_list
    all_tags_list.setFocus()
    tags_proxy = window.all_tags_editor.proxy_tag_counter_model
    tag_row = next(row for row in range(tags_proxy.rowCount())
                   if tags_proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
                   == 'cat')
    all_tags_list.selectionModel().setCurrentIndex(
        tags_proxy.index(tag_row, 0),
        all_tags_list.selectionModel().SelectionFlag.ClearAndSelect)
    _flush_events()
    QTest.keyClick(all_tags_list, Qt.Key.Key_Delete)
    _flush_events()
    # The filter is cleared and an image is selected again (the restore
    # wins over the fixup).
    assert window.image_list.filter_line_edit.text() == ''
    assert _selected_rows(window) == [_current_row(window)]
    assert _current_row(window) >= 0


def test_filter_cleared_with_out_of_bounds_image_index_selects_last_image(
        tagged_window):
    """A stored `image_index` out of bounds (images deleted while the
    filter was on) must not clear the current index: the restore clamps to
    the last image instead."""
    window = tagged_window
    window.settings.setValue('image_index', N_IMAGES + 40)
    window.image_list.filter_line_edit.setText('tag:cat')
    _flush_events()
    window.image_list.filter_line_edit.setText('')
    _flush_events()
    assert _current_row(window) == N_IMAGES - 1
    assert _selected_rows(window) == [N_IMAGES - 1]


def test_duplicates_toggle_off_with_out_of_bounds_image_index_selects_last_image(
        tagged_window):
    """The duplicates toggle's restore clamps the same way."""
    window = tagged_window
    window.settings.setValue('image_index', N_IMAGES + 40)
    window.image_list.filter_duplicates_button.setChecked(True)
    _flush_events()
    window.image_list.filter_duplicates_button.setChecked(False)
    _flush_events()
    assert _current_row(window) == N_IMAGES - 1
    assert _selected_rows(window) == [N_IMAGES - 1]


def test_sort_restore_keeps_deliberately_unselected_current(loaded_window):
    """A sort reset restores the current image even when it is deliberately
    not part of the selection (Ctrl+click deselecting it). The row-removal
    fixup is not connected to model resets, so it must not re-select it."""
    window = loaded_window
    for i, image in enumerate(window.image_list_model.images):
        image.tags = ['t'] * (N_IMAGES - i)
        window.image_list_model.write_image_tags_to_disk(image)
    _flush_events()
    _click(window, 3)
    _click(window, 3, Qt.KeyboardModifier.ControlModifier)  # deselect it
    assert _selected_rows(window) == []
    assert _current_row(window) == 3
    current_image_path = _current_image_path(window)
    window.image_list.sort_by_combo_box.setCurrentText('Tag count')
    _flush_events()
    # The current image is restored but stays unselected (deliberate).
    assert _selected_rows(window) == []
    assert _current_image_path(window) == current_image_path