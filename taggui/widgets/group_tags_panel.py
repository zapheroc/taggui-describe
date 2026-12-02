"""Unified grouped tags view for multi-image (variant) selections.

When two or more images are selected, the Image Tags pane switches to this
panel instead of the single-image tag list. It shows a single flat list of
every tag across the selection, each with a ``k/N`` badge counting how many of
the N selected images have it (a *common* tag reads ``N/N``; a *difference*
reads ``k/N`` with ``k < N``). The list stays in a stable first-appearance
order that is frozen for the whole review, so cycling the current image never
reshuffles it.

A "Only differences" filter hides the common tags without reordering anything,
and selecting a difference tag drives the grid split via
``partial_focus_changed``.

The panel only computes and displays the aggregate; the actual edits are
performed by the owning editor/model via the emitted signals, so all changes go
through the normal undo stack.
"""

from PySide6.QtCore import (QAbstractListModel, QItemSelectionModel,
                            QModelIndex, QSize, Qt, QTimer, Signal, Slot)
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPalette
from PySide6.QtWidgets import (QAbstractItemView, QApplication,
                               QHBoxLayout,
                               QListView, QMenu, QLabel,
                               QStyle,
                               QStyledItemDelegate, QStyleOptionViewItem,
                               QVBoxLayout, QWidget)

from utils.image import Image
from utils.settings import get_tag_separator

# Custom roles used by the tag model to carry the per-tag count and the total
# number of selected images through to the delegate.
COUNT_ROLE = Qt.ItemDataRole.UserRole + 1
TOTAL_ROLE = Qt.ItemDataRole.UserRole + 2


def compute_tag_rows(
        images: list[Image]) -> tuple[list[tuple[str, int]], int]:
    """Return ``(rows, total)`` for a list of images.

    ``rows`` is ``(tag, count)`` pairs for every tag present on any of the
    images, in order of first appearance across the selection (consistent with
    the normal Image Tags list, and stable when a tag's count changes). ``count``
    is how many of the images contain the tag, and ``total`` is the number of
    images, so a tag is *common* when ``count == total`` and a *difference*
    otherwise.
    """
    total = len(images)
    counts: dict[str, int] = {}
    order: list[str] = []
    for image in images:
        for tag in dict.fromkeys(image.tags):  # de-duplicate within an image
            if tag not in counts:
                counts[tag] = 0
                order.append(tag)
            counts[tag] += 1
    rows = [(tag, counts[tag]) for tag in order]
    return rows, total


class _UnifiedTagModel(QAbstractListModel):
    """Flat list of ``(tag, count)`` rows. Editable.

    Carries the per-tag count and the shared total through the count/total
    roles so the delegate can draw each row's ``k/N`` badge.
    """

    rename_requested = Signal(str, str)

    def __init__(self):
        super().__init__()
        self._rows: list[tuple[str, int]] = []
        self._total = 0

    def set_rows(self, rows: list[tuple[str, int]], total: int):
        self.beginResetModel()
        self._rows = list(rows)
        self._total = total
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def data(self, index: QModelIndex,
             role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        tag, count = self._rows[index.row()]
        if role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.EditRole):
            return tag
        if role == COUNT_ROLE:
            return count
        if role == TOTAL_ROLE:
            return self._total
        return None

    def setData(self, index: QModelIndex, value,
                role=Qt.ItemDataRole.EditRole) -> bool:
        if role != Qt.ItemDataRole.EditRole or not index.isValid():
            return False
        old_tag = self._rows[index.row()][0]
        new_tag = str(value).strip()
        if new_tag and new_tag != old_tag:
            # The actual rename resets this model, so it is deferred by the
            # panel until the in-place editor has closed. Return False so the
            # view does not try to update the (about-to-be-reset) row itself.
            self.rename_requested.emit(old_tag, new_tag)
        return False

    def flags(self, index: QModelIndex) -> Qt.ItemFlag:
        if not index.isValid():
            return Qt.ItemFlag.NoItemFlags
        return (Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsEditable)


class _UniformHeightDelegate(QStyledItemDelegate):
    """Item delegate whose row height matches the single-image Image Tags list.

    The single-image list uses ``TextEditItemDelegate``, whose ``sizeHint`` adds
    8 px to the default row height. This mirrors that exactly so the grouped
    (grid-view) tag list has identical vertical spacing; without it the custom
    delegate picks a slightly shorter row and the list looks denser.
    """

    def sizeHint(self, option: QStyleOptionViewItem,
                 index: QModelIndex) -> QSize:
        size = super().sizeHint(option, index)
        return QSize(size.width(), size.height() + 8)


class _TagBadgeDelegate(_UniformHeightDelegate):
    """Draws a tag on the left and its ``k/N`` badge on the right."""

    def paint(self, painter, option: QStyleOptionViewItem,
              index: QModelIndex):
        painter.save()
        option = QStyleOptionViewItem(option)
        self.initStyleOption(option, index)
        # Keep a selected row painted with the vivid "active" highlight even when
        # this list does not hold keyboard focus. Without this, losing focus
        # (e.g. after an add -> undo, when focus moves off the list) clears the
        # State_Active flag and the style falls back to the dim "inactive"
        # highlight, making the selection look greyed out.
        if option.state & QStyle.StateFlag.State_Selected:
            option.state |= QStyle.StateFlag.State_Active
        # Paint the (possibly selected) background using the current style, but
        # without its default text so we can lay out the tag and badge.
        option.text = ''
        style = (option.widget.style() if option.widget
                 else QApplication.style())
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, option,
                          painter, option.widget)

        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        if selected:
            text_color = option.palette.color(
                QPalette.ColorRole.HighlightedText)
        else:
            text_color = option.palette.color(QPalette.ColorRole.Text)
        badge_color = QColor(text_color)
        badge_color.setAlpha(150)

        count = index.data(COUNT_ROLE)
        total = index.data(TOTAL_ROLE)
        badge = f'{count}/{total}'
        metrics = option.fontMetrics
        badge_width = metrics.horizontalAdvance(badge) + 8
        # Lay the text out in exactly the same place as the single-image Image
        # Tags list so the two lists align pixel-for-pixel. That list uses
        # TextEditItemDelegate, which insets the row by +4 and then lets the
        # style position the text (adding its own margin). Mirror both steps by
        # asking the style for the text sub-rect of the +4 inset row, instead of
        # drawing at a hard-coded offset (which omits the style margin).
        text_option = QStyleOptionViewItem(option)
        text_option.rect = option.rect.adjusted(4, 0, 0, 0)
        # subElementRect gives the item's text area, but the style then insets
        # the text by a further `textMargin` (PM_FocusFrameHMargin + 1) on each
        # side when it actually draws it. The single-image list goes through the
        # style, so mirror that inset here; otherwise the grid text sits a few
        # pixels further left than the single-image list.
        text_margin = style.pixelMetric(
            QStyle.PixelMetric.PM_FocusFrameHMargin, option, option.widget) + 1
        content_rect = style.subElementRect(
            QStyle.SubElement.SE_ItemViewItemText, text_option,
            option.widget).adjusted(text_margin, 0, -text_margin, 0)

        painter.setPen(badge_color)
        painter.drawText(content_rect,
                         int(Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter),
                         badge)

        tag = index.data(Qt.ItemDataRole.DisplayRole)
        text_rect = content_rect.adjusted(0, 0, -badge_width, 0)
        elided = metrics.elidedText(tag, Qt.TextElideMode.ElideRight,
                                     text_rect.width())
        painter.setPen(text_color)
        painter.drawText(text_rect,
                         int(Qt.AlignmentFlag.AlignLeft
                             | Qt.AlignmentFlag.AlignVCenter),
                         elided)
        painter.restore()


class _TagListView(QListView):
    """List view whose Delete/Backspace asks the panel to remove the selection.

    Left/Right arrows are ignored so they bubble up to the Images pane, keeping
    the "arrow through the selected variants" navigation working while focus is
    in this panel. Up/Down navigate the tags; at the top/bottom edge they ask
    the panel to move to the previous/next selected image instead (so the
    multi-image selection is never lost). Ctrl+Up/Down selects an image
    outside the selection, but that is handled by the window-wide Ctrl+Up/
    Down shortcuts (go_to_previous_image / go_to_next_image), so this list
    only consumes those key events to stop the default navigation from also
    running.

    Typing a printable character with a tag selected does the default QListView
    type-ahead (finding a tag to remove), matching the single-image Image Tags
    list; the owning editor's event filter only redirects typing to the Add
    Tag box when no tag is selected (and when it is on the other grouped
    controls).
    """

    delete_requested = Signal()
    # Emitted with -1 (Up at the top) or 1 (Down at the bottom) when the user
    # tries to navigate past the edge of this list.
    edge_navigation = Signal(int)

    def __init__(self):
        super().__init__()
        self.setSelectionMode(
            QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.setWordWrap(True)
        self.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed)
        self._syncing_selection_colors = False
        self._sync_inactive_selection_colors()

    def changeEvent(self, event):
        super().changeEvent(event)
        if (event.type() == event.Type.PaletteChange
                and not self._syncing_selection_colors):
            self._syncing_selection_colors = True
            self._sync_inactive_selection_colors()
            self._syncing_selection_colors = False

    def _sync_inactive_selection_colors(self):
        palette = self.palette()
        for role in (QPalette.ColorRole.Highlight,
                     QPalette.ColorRole.HighlightedText):
            active_color = palette.color(QPalette.ColorGroup.Active, role)
            palette.setColor(QPalette.ColorGroup.Inactive, role, active_color)
        self.setPalette(palette)

    def _at_edge(self, direction: int) -> bool:
        """Whether the current tag is at the top (dir<0) or bottom (dir>0)."""
        model = self.model()
        count = model.rowCount() if model is not None else 0
        if count == 0:
            return True
        row = self.currentIndex().row()
        if row < 0:
            # Nothing is focused yet; let the default navigation pick a tag.
            return False
        return row <= 0 if direction < 0 else row >= count - 1

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        modifiers = event.modifiers()
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            if self.selectedIndexes():
                self.delete_requested.emit()
            return
        if key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            event.ignore()
            return
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            direction = -1 if key == Qt.Key.Key_Up else 1
            control_pressed = bool(
                modifiers & Qt.KeyboardModifier.ControlModifier)
            shift_pressed = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
            if control_pressed and not shift_pressed:
                # See the class docstring: the window-wide Ctrl+Up/Down
                # shortcuts select the image outside the selection; only
                # consume the key event here.
                return
            if modifiers == Qt.KeyboardModifier.NoModifier:
                if self._at_edge(direction):
                    self.edge_navigation.emit(direction)
                    return
                super().keyPressEvent(event)
                return
        super().keyPressEvent(event)

    def selected_tags(self) -> list[str]:
        return [str(index.data(Qt.ItemDataRole.DisplayRole))
                for index in self.selectedIndexes()
                if index.data(Qt.ItemDataRole.DisplayRole)]

    def copy_selected_tags_to_clipboard(self) -> bool:
        """Copy this list's selected tags, matching the normal Image Tags list.

        The window-wide "Copy Tags" (Ctrl+C) shortcut walks up from the focused
        widget looking for this method; returning True tells it the copy was
        handled here instead of copying every tag of every selected image.
        """
        tags = self.selected_tags()
        if not tags:
            return False
        QApplication.clipboard().setText(get_tag_separator().join(tags))
        return True


class _ClickableLabel(QLabel):
    """A text label that acts like a link: it emits ``clicked`` when pressed,
    shows a pointing-hand cursor, and underlines on hover. Its text colour is
    driven by the parent (bright when active, muted when not) via ``set_color``;
    the look of the text otherwise never changes.
    """

    clicked = Signal()

    def __init__(self, text: str = ''):
        super().__init__(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_color(self, color: QColor):
        self.setStyleSheet(f'color: {color.name()};')

    def _set_underline(self, on: bool):
        font = self.font()
        font.setUnderline(on)
        self.setFont(font)

    def enterEvent(self, event):
        self._set_underline(True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._set_underline(False)
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class SummaryFilter(QWidget):
    """The ``N common · M differences`` status text, with each half clickable to
    filter the tag list. Clicking a half activates that filter (and brightens
    that half); clicking the active half again returns to showing all tags. The
    look is unchanged except that the active half is brightened and the inactive
    half dimmed.
    """

    # Emitted with the half that was clicked: 'common' or 'differences'.
    half_clicked = Signal(str)

    def __init__(self):
        super().__init__()
        self.common_label = _ClickableLabel('0 common')
        self.dot_label = QLabel('\u00b7')
        self.diff_label = _ClickableLabel('0 differences')
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.common_label)
        layout.addWidget(self.dot_label)
        layout.addWidget(self.diff_label)
        self.common_label.clicked.connect(
            lambda: self.half_clicked.emit('common'))
        self.diff_label.clicked.connect(
            lambda: self.half_clicked.emit('differences'))

    def set_counts(self, common: int, differences: int):
        self.common_label.setText(f'{common} common')
        self.diff_label.setText(f'{differences} differences')

    def set_active(self, mode: str):
        """Brighten the active half (mode 'common'/'differences') and dim the
        rest. 'all' dims both. Colours are read from the palette so this works
        in both light and dark themes."""
        palette = self.palette()
        active = palette.color(QPalette.ColorRole.WindowText)
        muted = palette.color(QPalette.ColorGroup.Disabled,
                              QPalette.ColorRole.WindowText)
        self.common_label.set_color(
            active if mode == 'common' else muted)
        self.diff_label.set_color(
            active if mode == 'differences' else muted)
        self.dot_label.setStyleSheet(f'color: {muted.name()};')


class GroupTagsPanel(QWidget):
    """The unified grouped-tags panel shown for multi-image selections."""

    # Remove the given tags from every selected image.
    remove_from_all_requested = Signal(list)
    # Add the given tags to every selected image (promote a difference to
    # common).
    add_to_all_requested = Signal(list)
    # Remove the given tags from just the current (highlighted) image.
    remove_from_current_requested = Signal(list)
    # Add the given tags to just the current (highlighted image).
    add_to_current_requested = Signal(list)
    # The set of currently-selected *difference* tags changed. Carries the list
    # of selected tags that are not on every image (empty when nothing, or only
    # common tags, is selected) so the grid can split by them.
    partial_focus_changed = Signal(list)
    # Move the current image to the previous (-1) / next (1) selected image,
    # requested when arrowing past the top/bottom of the tag list.
    cycle_image_requested = Signal(int)
    # Rename a tag (old, new) on the selected images that contain it.
    rename_tag_requested = Signal(str, str)
    # The tag-list filter changed via the clickable summary. Carries the new
    # mode: 'all', 'common', or 'differences'. Used to drive the Add Tag scope
    # button (differences -> current-image-only, common -> all).
    filter_mode_changed = Signal(str)

    def __init__(self):
        super().__init__()
        # Optional callable returning the current image's tags (or None). Set
        # by the Image Tags editor so the context menu only offers the
        # "current image" actions when they would change something.
        self.current_image_tags_provider = None
        self._model = _UnifiedTagModel()
        # The active tag-list filter: 'all' shows every tag, 'common' shows only
        # tags on every selected image (k == N), 'differences' shows only tags
        # missing from at least one (k < N).
        self._filter_mode = 'all'
        # Row to reselect after the next model refresh, so deleting/editing a
        # tag keeps the cursor at the same position instead of resetting to the
        # top (mirrors the normal Image Tags list). One-shot: set right before
        # an edit is requested, consumed by the next refresh.
        self._pending_anchor: int | None = None
        # Stable display order for the tag list. Every tag seen is assigned a
        # permanent slot number the first time it appears; the list is always
        # shown sorted by that slot. Slots are never pruned, so a tag that
        # vanishes (removed from every image, or its only image deselected)
        # reclaims its exact position if it comes back via undo/redo or by
        # reselecting the image. A brand-new tag (manual add or auto-caption),
        # or a fully-removed tag that is manually re-added, gets a fresh slot
        # at the end. A renamed tag takes over the old name's slot.
        # `_order_key` is the image paths of the last grid selection. The slots
        # are kept while each new grid selection shares an image with the last
        # one, and rebuilt from natural first-appearance order otherwise (and
        # when a directory is loaded).
        self._order_key: frozenset[str] | None = None
        self._slot_of: dict[str, float] = {}
        self._next_slot = 0
        # Incremented whenever the slots are rebuilt, so a tag order saved with
        # an undo entry is only restored into the order it came from.
        self._order_generation = 0
        # Tags that were present at the previous refresh. Used to tell a tag
        # that (re)appeared on a normal edit (-> fresh slot at the end) from one
        # that was merely restored by undo/redo (-> keep its permanent slot).
        self._present_prev: set[str] = set()
        # Tags to select after the next refresh (undo/redo re-adds): mirrors the
        # single-image list, which selects a re-added tag. One-shot.
        self._pending_select_tags: list[str] = []
        # The full ordered rows for the current selection (all tags, before the
        # "Only differences" filter) and the shared image count. Kept so the
        # filter can be toggled without recomputing from the images.
        self._rows_full: list[tuple[str, int]] = []
        self._total = 0

        # The clickable common/differences summary. Created here but placed by
        # ImageTagsEditor in the bottom status row (where the token count shows
        # for a single image). Clicking a half filters the tag list; the tag
        # list itself gets the full panel height.
        self.summary_label = SummaryFilter()
        self.summary_label.half_clicked.connect(self._on_summary_half_clicked)

        self.tag_list = _TagListView()
        self.tag_list.setModel(self._model)
        self.tag_list.setItemDelegate(_TagBadgeDelegate(self))
        self.tag_list.delete_requested.connect(self._remove_selected)
        self.tag_list.customContextMenuRequested.connect(
            self._show_context_menu)
        self.tag_list.selectionModel().selectionChanged.connect(
            self._on_selection_changed)
        self.tag_list.edge_navigation.connect(self._on_edge)
        self._model.rename_requested.connect(self._on_rename_requested)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.tag_list)

        self._refresh_summary()

    # ------------------------------------------------------------------
    # Population and stable ordering
    # ------------------------------------------------------------------
    def set_images(self, images: list[Image], restore_positions: bool = False,
                   renames: dict[str, list[str]] | None = None,
                   saved_order=None):
        """Show the tags of ``images``.

        ``restore_positions`` is set for an undo/redo, with ``saved_order``
        the tag order saved (by ``order_state``) just before the change being
        undone/redone. ``renames`` maps each tag renamed by this change to its
        replacement(s), so the new name keeps the old one's position.
        """
        rows, total = compute_tag_rows(images)
        counts = dict(rows)
        present = [tag for tag, _ in rows]  # natural first-appearance order
        present_set = set(present)
        order_key = frozenset(str(image.path) for image in images)
        same_selection = order_key == self._order_key
        if not same_selection:
            # Keep the remembered positions while the new selection shares an
            # image with the last one; otherwise start a fresh order.
            if order_key and not order_key & (self._order_key or frozenset()):
                self.reset_order_memory()
            if order_key:
                self._order_key = order_key
            self._present_prev = set()
        # When an external edit (auto-captioning, undo/redo) changes the tags of
        # the same selection without the panel setting an explicit row anchor,
        # remember the selected tags by name so they stay selected across the
        # model reset below, mirroring the normal Image Tags list. Panel edits
        # (delete/rename/add) instead restore the cursor by row via the pending
        # anchor, so skip name-based preservation for those.
        preserve = same_selection and self._pending_anchor is None
        prev_tags = self.tag_list.selected_tags() if preserve else []
        # Assign / keep permanent slots (see _slot_of docs in __init__).
        if not same_selection:
            # Selection changed: remembered tags keep their slots; tags never
            # seen before go to the end in natural first-appearance order.
            for tag in present:
                self._assign_slot(tag)
        elif restore_positions:
            # Undo/redo: put every tag back where it was before the change, so
            # a returning tag reclaims its exact position. Only a tag never
            # seen before (shouldn't normally happen) gets a new end slot.
            self._apply_order_state(saved_order)
            for tag in present:
                if tag not in self._slot_of:
                    self._assign_slot(tag)
        else:
            # Normal edit: a renamed tag takes the old name's slot; any other
            # tag that just (re)appeared gets a fresh slot at the end; tags
            # already present keep their slots.
            renamed = self._apply_renames(renames or {}, present_set)
            for tag in present:
                if tag in renamed:
                    continue
                if tag not in self._present_prev or tag not in self._slot_of:
                    self._assign_slot(tag, force_end=True)
        ordered_tags = sorted(present, key=lambda tag: self._slot_of[tag])
        self._rows_full = [(tag, counts[tag]) for tag in ordered_tags]
        self._total = total
        # Undo/redo that re-adds tag(s): select the last re-added tag, matching
        # the single-image list, so the undo/redo's effect is visible.
        # `restore_positions` is set only for an undo/redo history restore.
        if restore_positions and same_selection:
            readded = [tag for tag in ordered_tags
                       if tag not in self._present_prev]
            if readded:
                self._pending_select_tags = readded[-1:]
                prev_tags = []
        self._present_prev = present_set
        self._refresh_view(prev_tags)

    def _assign_slot(self, tag: str, force_end: bool = False):
        """Give ``tag`` a permanent slot. ``force_end`` (a manual/auto re-add of
        a tag that was gone) moves it to a fresh slot at the end even if it had
        one before."""
        if force_end or tag not in self._slot_of:
            self._slot_of[tag] = self._next_slot
            self._next_slot += 1

    def reset_order_memory(self):
        """Forget every remembered tag position (e.g. a new directory was
        loaded), so the next grid selection starts in natural order."""
        self._order_key = None
        self._slot_of = {}
        self._next_slot = 0
        self._order_generation += 1
        self._present_prev = set()

    def order_state(self):
        """The current tag order, to be saved with an undo entry and passed
        back to ``set_images`` when that entry is undone or redone."""
        return self._order_generation, dict(self._slot_of)

    def _apply_order_state(self, state):
        """Put tags back in the positions saved by ``order_state``, unless the
        order has been rebuilt since. Tags seen only after the save keep their
        current positions."""
        if state is None:
            return
        generation, slots = state
        if generation == self._order_generation:
            self._slot_of.update(slots)

    def _apply_renames(self, renames: dict[str, list[str]],
                       present: set[str]) -> set[str]:
        """Give each replacement of a renamed tag the old tag's slot (several
        replacements are placed together, in order, before the next tag). This
        includes a replacement that was already shown on only some of the
        images (the rename merged into it): it moves to the old tag's place. A
        replacement that was already on every image keeps its own slot. The
        old tag keeps its slot too, so an undo brings it back in place.
        Returns the tags given a slot."""
        placed: set[str] = set()
        prev_counts = dict(self._rows_full)
        old_tags = sorted((tag for tag in renames
                           if tag in self._present_prev
                           and tag in self._slot_of),
                          key=lambda tag: self._slot_of[tag])
        # A target that is itself renamed by this change (e.g. a swap) keeps its
        # own slot.
        for old_tag in old_tags:
            new_tags = [tag for tag in dict.fromkeys(renames[old_tag])
                        if tag in present and tag not in placed
                        and (tag not in self._present_prev
                             or (tag not in renames
                                 and prev_counts.get(tag, 0) < self._total))]
            if not new_tags:
                continue
            base = self._slot_of[old_tag]
            following = min((slot for slot in self._slot_of.values()
                             if slot > base), default=base + 1)
            step = (following - base) / len(new_tags)
            for position, tag in enumerate(new_tags):
                self._slot_of[tag] = base + position * step
                placed.add(tag)
        return placed

    def _refresh_view(self, prev_tags: list[str]):
        """Apply the current filter, repopulate the model, and restore state."""
        if self._filter_mode == 'differences':
            displayed = [(tag, count) for tag, count in self._rows_full
                         if count < self._total]
        elif self._filter_mode == 'common':
            displayed = [(tag, count) for tag, count in self._rows_full
                         if count >= self._total]
        else:
            displayed = list(self._rows_full)
        self._model.set_rows(displayed, self._total)
        self._refresh_summary()
        displayed_tags = [tag for tag, _ in displayed]
        # A pending re-added-tag selection (undo/redo) takes precedence over
        # restoring the cursor row or the prior selection.
        if self._pending_select_tags:
            wanted = self._pending_select_tags
            self._pending_select_tags = []
            self._pending_anchor = None
            self._reselect_tags(self.tag_list, displayed_tags, wanted)
            self.partial_focus_changed.emit(self._selected_difference_tags())
            return
        # Resetting the model above clears any selection. If an edit was just
        # made, restore the cursor to the same row so the position is preserved
        # (consistent with the normal Image Tags list).
        self._restore_anchor(self.tag_list, self._model, self._pending_anchor)
        self._pending_anchor = None
        # For external edits (or a filter toggle), reselect the previously
        # selected tags by name so the user's selection is maintained.
        if prev_tags:
            self._reselect_tags(self.tag_list, displayed_tags, prev_tags)
        # Report the (possibly restored) difference selection so the grid split
        # stays in sync.
        self.partial_focus_changed.emit(self._selected_difference_tags())

    def _difference_tag_set(self) -> set[str]:
        return {tag for tag, count in self._rows_full if count < self._total}

    def _selected_difference_tags(self) -> list[str]:
        """The selected tags that are not on every image (drive the grid split).

        Selecting a common tag alone yields an empty list, so the grid reverts
        to its normal (unsplit) layout.
        """
        differences = self._difference_tag_set()
        return [tag for tag in self.tag_list.selected_tags()
                if tag in differences]

    @staticmethod
    def _anchor_row(list_view: '_TagListView') -> int | None:
        """The topmost selected row in a list, used as the restore position."""
        rows = [index.row() for index in list_view.selectedIndexes()]
        return min(rows) if rows else None

    def remember_anchor_for_add(self, list_view: '_TagListView'):
        """Stash the tag list's selected row so it is restored on the next
        refresh.

        Used when typing on the tag list auto-focuses the Add Tag box: after the
        tag is added (which resets the model and clears the selection), the
        previously selected tag is reselected, matching the normal Image Tags
        list.
        """
        self._pending_anchor = self._anchor_row(self.tag_list)

    @staticmethod
    def _restore_anchor(list_view: '_TagListView',
                        model: QAbstractListModel, anchor: int | None):
        """Reselect the tag now at ``anchor`` after a refresh.

        Matches the normal Image Tags list: select the row that took the deleted
        row's place, or the last row if the list got shorter.
        """
        if anchor is None:
            return
        count = model.rowCount()
        if count == 0:
            return
        row = anchor if anchor < count else count - 1
        index = model.index(row)
        list_view.setCurrentIndex(index)
        list_view.selectionModel().select(
            index, QItemSelectionModel.SelectionFlag.ClearAndSelect)

    @staticmethod
    def _reselect_tags(list_view: '_TagListView', ordered_tags: list[str],
                       wanted_tags: list[str]):
        """Reselect the given tags by name after a refresh.

        Used to preserve the user's selection across an external tag change
        (auto-captioning, undo/redo) or a filter toggle that resets the model:
        any of ``wanted_tags`` still present is reselected at its new row.
        """
        row_by_tag = {tag: row for row, tag in enumerate(ordered_tags)}
        rows = sorted(row_by_tag[tag] for tag in wanted_tags
                      if tag in row_by_tag)
        if not rows:
            return
        model = list_view.model()
        selection_model = list_view.selectionModel()
        selection_model.clearSelection()
        for row in rows:
            selection_model.select(
                model.index(row), QItemSelectionModel.SelectionFlag.Select)
        # Set the current (cursor) row WITHOUT disturbing the selection just
        # built above. ``setCurrentIndex`` issues a clear-and-select command in
        # the real windowed app, which wipes the multi-row selection;
        # ``NoUpdate`` moves only the cursor.
        selection_model.setCurrentIndex(
            model.index(rows[0]), QItemSelectionModel.SelectionFlag.NoUpdate)

    # ------------------------------------------------------------------
    # Selection / navigation
    # ------------------------------------------------------------------
    @Slot()
    def _on_selection_changed(self, *args):
        self.partial_focus_changed.emit(self._selected_difference_tags())

    @Slot(str)
    def _on_summary_half_clicked(self, half: str):
        # Clicking a half activates that filter; clicking the active half again
        # returns to 'all'. The filter drives the tag list; the editor listens
        # to filter_mode_changed to auto-set the Add Tag scope button.
        new_mode = 'all' if self._filter_mode == half else half
        if new_mode == self._filter_mode:
            return
        self._filter_mode = new_mode
        self._refresh_view(self.tag_list.selected_tags())
        self.filter_mode_changed.emit(new_mode)

    def reset_filter(self):
        """Return the tag-list filter to 'all' without emitting a change (used
        when entering the grouped view for a fresh selection)."""
        if self._filter_mode == 'all':
            return
        self._filter_mode = 'all'
        self._refresh_view(self.tag_list.selected_tags())

    def focus_first_tag(self) -> bool:
        """Focus the tag list and select its first tag.

        Used by the "Focus Image Tags List" shortcut while the grouped view is
        showing. Returns False when there is no tag to focus.
        """
        return self._focus_list_edge(self.tag_list, self._model, at_top=True)

    def _focus_list_edge(self, list_view: '_TagListView',
                         model: QAbstractListModel, at_top: bool) -> bool:
        """Move keyboard focus/selection to the top or bottom of the tag list.

        Returns False (so the caller can fall back to cycling images) when the
        list is hidden or empty.
        """
        if not list_view.isVisible() or model.rowCount() == 0:
            return False
        row = 0 if at_top else model.rowCount() - 1
        index = model.index(row)
        list_view.setFocus()
        list_view.setCurrentIndex(index)
        list_view.selectionModel().select(
            index, QItemSelectionModel.SelectionFlag.ClearAndSelect)
        return True

    @Slot(int)
    def _on_edge(self, direction: int):
        # Arrowing past the top/bottom of the single list moves to the previous
        # or next selected image, keeping the multi-image selection intact.
        self.cycle_image_requested.emit(direction)

    def _refresh_summary(self):
        total_tags = len(self._rows_full)
        difference_count = sum(1 for _, count in self._rows_full
                               if count < self._total)
        common_count = total_tags - difference_count
        self.summary_label.set_counts(common_count, difference_count)
        self.summary_label.set_active(self._filter_mode)

    # ------------------------------------------------------------------
    # Edits
    # ------------------------------------------------------------------
    @Slot()
    def _remove_selected(self):
        tags = self.tag_list.selected_tags()
        if tags:
            self._pending_anchor = self._anchor_row(self.tag_list)
            self.remove_from_all_requested.emit(tags)
            self._pending_anchor = None

    @staticmethod
    def _tag_at(list_view: '_TagListView', position) -> str:
        """The tag under the given viewport position, or '' if none."""
        index = list_view.indexAt(position)
        if not index.isValid():
            return ''
        data = index.data(Qt.ItemDataRole.DisplayRole)
        return str(data) if data else ''

    def currently_selected_tags(self) -> list[str]:
        """Tags selected in the panel, for the grid cell context menu.

        Returns an empty list when nothing is selected.
        """
        return self.tag_list.selected_tags()

    def remember_selected_tags_anchor(self):
        """Stash the tag list's cursor row so it survives the next refresh.

        Used before a grid cell context-menu add/remove so the Image Tags pane
        keeps its position after the edit's model reset.
        """
        if self.tag_list.selected_tags():
            self.remember_anchor_for_add(self.tag_list)

    def _copy_tags(self):
        self.tag_list.copy_selected_tags_to_clipboard()

    def _on_rename_requested(self, old_tag: str, new_tag: str):
        """Defer an in-place rename until the item editor has fully closed.

        Performing the rename synchronously inside the model's setData would
        reset the model while its editor is still closing, which can crash. So
        we stash the cursor position and fire the rename on the next event-loop
        tick, when the editor is gone.
        """
        anchor = self._anchor_row(self.tag_list)
        QTimer.singleShot(
            0, lambda: self._emit_rename(anchor, old_tag, new_tag))

    def _emit_rename(self, anchor: int | None, old_tag: str, new_tag: str):
        # The renamed tag keeps its position (the model reports the rename, see
        # `_apply_renames`), so the pending anchor restores the cursor to it.
        self._pending_anchor = anchor
        self.rename_tag_requested.emit(old_tag, new_tag)
        self._pending_anchor = None

    def _show_context_menu(self, position):
        tags = self.tag_list.selected_tags()
        if not tags:
            return
        differences = self._difference_tag_set()
        # "Add" only makes sense for tags missing from some images; offer it
        # when any selected tag is a difference (adding a common tag is a no-op).
        any_difference = any(tag in differences for tag in tags)
        # The current-image actions are only offered when they would do
        # something to the current image.
        current_tags = None
        if self.current_image_tags_provider is not None:
            current_tags = self.current_image_tags_provider()
        if current_tags is None:
            can_add_current = any_difference
            can_remove_current = True
        else:
            can_add_current = any(tag not in current_tags for tag in tags)
            can_remove_current = any(tag in current_tags for tag in tags)
        menu = QMenu(self)
        copy_action = menu.addAction(
            'Copy Tags' if len(tags) > 1 else 'Copy Tag')
        menu.addSeparator()
        add_all_action = None
        add_current_action = None
        remove_current_action = None
        # Group by scope (all selected vs. current image) so choosing a scope is
        # a deliberate top-block vs. bottom-block decision, with a separator to
        # make the boundary unmistakable. Add sits before Remove within each.
        if any_difference:
            add_all_action = menu.addAction('Add to all selected')
        remove_all_action = menu.addAction('Remove from all selected')
        if can_add_current or can_remove_current:
            menu.addSeparator()
        if can_add_current:
            add_current_action = menu.addAction('Add to current image')
        if can_remove_current:
            remove_current_action = menu.addAction('Remove from current image')
        chosen = menu.exec(self.tag_list.viewport().mapToGlobal(position))
        if chosen is None:
            return
        # Copy doesn't reorder the list, so it doesn't touch the anchor.
        if chosen == copy_action:
            self._copy_tags()
            return
        # Preserve the cursor position across the refresh the edit triggers.
        self._pending_anchor = self._anchor_row(self.tag_list)
        if chosen == add_all_action:
            self.add_to_all_requested.emit(tags)
        elif chosen == add_current_action:
            self.add_to_current_requested.emit(tags)
        elif chosen == remove_all_action:
            self.remove_from_all_requested.emit(tags)
        elif chosen == remove_current_action:
            self.remove_from_current_requested.emit(tags)
        # Clear if the edit was a no-op (no refresh consumed the anchor).
        self._pending_anchor = None
