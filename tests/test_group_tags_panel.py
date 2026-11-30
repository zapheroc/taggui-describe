"""
The multi-image (variant) grouped tags view,
`widgets/group_tags_panel.py`:

- `compute_tag_rows`: the pure aggregate — every tag across the selection with
  a per-tag `count` (how many of the N images have it) and the shared `total`,
  in stable first-appearance order, de-duplicated within an image.
- `GroupTagsPanel`: the widget that shows the flat list with its `k/N` badges,
  the clickable "N common · M differences" summary filter, and the edit signals
  (remove/add to all / to the current image, partial-focus, image cycling, the
  deferred in-place rename). The panel only *computes and displays* the
  aggregate; the edits go out as signals for the owning editor to act on.

`widgets.group_tags_panel` is light (Qt only): no ML libraries are imported.
"""
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from utils.image import Image
from widgets.group_tags_panel import (COUNT_ROLE, TOTAL_ROLE, GroupTagsPanel,
                                      compute_tag_rows)


def _img(path: str, *tags: str) -> Image:
    """A bare `Image` (real tags, a placeholder path) for panel tests."""
    return Image(path=Path(path), dimensions=(8, 8), tags=list(tags))


def _panel(qtbot) -> GroupTagsPanel:
    panel = GroupTagsPanel()
    qtbot.add_widget(panel)
    return panel


# --- compute_tag_rows --------------------------------------------------------

class TestComputeTagRows:

    def test_empty(self):
        assert compute_tag_rows([]) == ([], 0)

    def test_single_image_all_common(self):
        rows, total = compute_tag_rows([_img('a.png', 'x', 'y')])
        assert total == 1
        assert rows == [('x', 1), ('y', 1)]  # every tag is common (1/1)

    def test_counts_and_first_appearance_order(self):
        images = [_img('a.png', 'alpha', 'bravo'),
                  _img('b.png', 'bravo', 'charlie'),
                  _img('c.png', 'alpha')]
        rows, total = compute_tag_rows(images)
        assert total == 3
        # First appearance: alpha (a), bravo (a), charlie (b) — not sorted.
        assert rows == [('alpha', 2), ('bravo', 2), ('charlie', 1)]

    def test_de_duplicated_within_an_image(self):
        images = [_img('a.png', 'a', 'a', 'b'), _img('b.png', 'a')]
        rows, total = compute_tag_rows(images)
        assert total == 2
        # The doubled 'a' on image 1 counts once for that image.
        assert rows == [('a', 2), ('b', 1)]

    def test_common_iff_count_equals_total(self):
        rows, total = compute_tag_rows([_img('a.png', 'x', 'y'),
                                        _img('b.png', 'x')])
        counts = dict(rows)
        assert counts['x'] == total      # common
        assert counts['y'] < total       # a difference
        assert [tag for tag, count in rows if count == total] == ['x']

    def test_order_is_first_appearance_not_alphabetical(self):
        # 'zeta' first even though 'alpha' sorts before it.
        rows, _ = compute_tag_rows([_img('a.png', 'zeta', 'alpha')])
        assert [tag for tag, _ in rows] == ['zeta', 'alpha']

    def test_total_is_image_count_even_with_no_tags(self):
        rows, total = compute_tag_rows([_img('a.png'), _img('b.png')])
        assert rows == []
        assert total == 2


# --- GroupTagsPanel ----------------------------------------------------------

class TestGroupTagsPanel:

    # Two images: alpha is on 1/2 (a difference), bravo on 2/2 (common).
    IMAGES = [_img('a.png', 'alpha', 'bravo'), _img('b.png', 'bravo')]

    def test_set_images_populates_rows(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        model = panel._model
        assert model.rowCount() == 2
        assert model.data(model.index(0), Qt.ItemDataRole.DisplayRole) == 'alpha'
        assert model.data(model.index(0), COUNT_ROLE) == 1
        assert model.data(model.index(0), TOTAL_ROLE) == 2
        assert model.data(model.index(1), Qt.ItemDataRole.DisplayRole) == 'bravo'
        assert model.data(model.index(1), COUNT_ROLE) == 2
        assert model.data(model.index(1), TOTAL_ROLE) == 2

    def test_summary_counts_common_and_differences(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        assert panel.summary_label.common_label.text() == '1 common'
        assert panel.summary_label.diff_label.text() == '1 differences'

    def test_filter_differences_hides_common(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        modes = []
        panel.filter_mode_changed.connect(modes.append)
        panel.summary_label.half_clicked.emit('differences')
        model = panel._model
        assert modes == ['differences']
        # Only the difference (alpha) remains; the common bravo is hidden.
        assert model.rowCount() == 1
        assert model.data(model.index(0), Qt.ItemDataRole.DisplayRole) == 'alpha'

    def test_filter_common_shows_only_common(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        panel.summary_label.half_clicked.emit('common')
        model = panel._model
        assert model.rowCount() == 1
        assert model.data(model.index(0), Qt.ItemDataRole.DisplayRole) == 'bravo'

    def test_clicking_active_half_returns_to_all(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        modes = []
        panel.filter_mode_changed.connect(modes.append)
        panel.summary_label.half_clicked.emit('common')   # -> 'common'
        panel.summary_label.half_clicked.emit('common')   # active half -> 'all'
        assert modes == ['common', 'all']
        assert panel._model.rowCount() == 2

    def test_reset_filter_is_silent(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        panel.summary_label.half_clicked.emit('common')
        modes = []
        panel.filter_mode_changed.connect(modes.append)
        panel.reset_filter()
        assert modes == []            # no change is emitted
        assert panel._filter_mode == 'all'
        assert panel._model.rowCount() == 2

    def test_remove_selected_emits_remove_from_all(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        removed = []
        panel.remove_from_all_requested.connect(removed.append)
        panel.tag_list.setCurrentIndex(panel._model.index(0))  # select alpha
        panel._remove_selected()
        assert removed == [['alpha']]

    def test_delete_key_triggers_remove(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        removed = []
        panel.remove_from_all_requested.connect(removed.append)
        panel.tag_list.setCurrentIndex(panel._model.index(0))  # select alpha
        qtbot.keyClick(panel.tag_list, Qt.Key.Key_Delete)
        assert removed == [['alpha']]

    def test_partial_focus_selected_difference(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        fired = []
        panel.partial_focus_changed.connect(fired.append)
        panel.tag_list.setCurrentIndex(panel._model.index(0))  # alpha (diff)
        assert fired[-1] == ['alpha']

    def test_partial_focus_common_tag_is_empty(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        fired = []
        panel.partial_focus_changed.connect(fired.append)
        panel.tag_list.setCurrentIndex(panel._model.index(1))  # bravo (common)
        assert fired[-1] == []

    def test_cycle_image_up_at_top(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        cycles = []
        panel.cycle_image_requested.connect(cycles.append)
        panel.tag_list.setCurrentIndex(panel._model.index(0))  # top row
        qtbot.keyClick(panel.tag_list, Qt.Key.Key_Up)
        assert cycles == [-1]

    def test_cycle_image_down_at_bottom(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        cycles = []
        panel.cycle_image_requested.connect(cycles.append)
        panel.tag_list.setCurrentIndex(panel._model.index(1))  # bottom row
        qtbot.keyClick(panel.tag_list, Qt.Key.Key_Down)
        assert cycles == [1]

    def test_rename_is_deferred_until_the_editor_closes(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        renamed = []
        panel.rename_tag_requested.connect(
            lambda old, new: renamed.append((old, new)))
        result = panel._model.setData(panel._model.index(0), 'zeta',
                                      Qt.ItemDataRole.EditRole)
        assert result is False          # the model defers, it never edits itself
        assert renamed == []            # not yet: the emit is one tick later
        qtbot.waitUntil(lambda: len(renamed) > 0, timeout=1000)
        assert renamed == [('alpha', 'zeta')]

    def test_renamed_tag_keeps_its_position(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images([_img('a.png', 'alpha', 'bravo'),
                          _img('b.png', 'bravo')])
        assert [panel._model.data(panel._model.index(i),
                                  Qt.ItemDataRole.DisplayRole)
                for i in range(panel._model.rowCount())] == ['alpha', 'bravo']
        # Rename alpha -> zeta: the new name takes over alpha's slot.
        panel.set_images([_img('a.png', 'zeta', 'bravo'), _img('b.png', 'bravo')],
                         renames={'alpha': ['zeta']})
        assert [panel._model.data(panel._model.index(i),
                                  Qt.ItemDataRole.DisplayRole)
                for i in range(panel._model.rowCount())] == ['zeta', 'bravo']

    def test_copy_selected_tags_to_clipboard(self, qtbot):
        panel = _panel(qtbot)
        panel.set_images(self.IMAGES)
        panel.tag_list.setCurrentIndex(panel._model.index(0))  # select alpha
        assert panel.tag_list.copy_selected_tags_to_clipboard() is True
        assert QApplication.clipboard().text() == 'alpha'
