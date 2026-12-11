from collections import Counter

from PySide6.QtCore import QAbstractListModel, Qt, Signal, Slot
from PySide6.QtWidgets import QMessageBox

from utils.image import Image
from utils.utils import get_confirmation_dialog_reply, list_with_and, pluralize


class TagCounterModel(QAbstractListModel):
    tags_renaming_requested = Signal(list, str)

    def __init__(self):
        super().__init__()
        self.tag_counter = Counter()
        self.most_common_tags = []
        self.all_tags_list = None
        # While a captioning run is in flight, the per-caption updates in
        # `count_tags` / `apply_tag_delta` refresh the counts without
        # resetting the model. The All Tags view reset re-lays out every tag
        # row (tens of milliseconds with a large tag vocabulary), and the
        # user is watching the captioning console, not the All Tags list,
        # while a run is in flight, so the view is updated once, at the end
        # of the run (`flush_view_reset`) or when the user interacts with
        # the All Tags pane. The main window sets the flag for the duration
        # of a run (see `AutoCaptioner.is_captioning_changed`).
        self.defer_view_reset = False
        self._view_reset_pending = False

    def _notify_all_tags_view(self):
        """
        Refresh the All Tags view for the new `most_common_tags`, or mark
        it stale while a captioning run defers the reset (see
        `defer_view_reset`). While deferred, the view keeps showing the
        counts and order of the last reset until `flush_view_reset` runs.
        """
        if self.defer_view_reset:
            self._view_reset_pending = True
        else:
            self.beginResetModel()
            self.endResetModel()

    def flush_view_reset(self):
        """
        Apply the All Tags view reset deferred by a captioning run, if
        one is pending. A no-op when nothing is deferred, so it is cheap
        to call from every interaction with the All Tags pane.
        """
        if self._view_reset_pending:
            self._view_reset_pending = False
            self.beginResetModel()
            self.endResetModel()

    def rowCount(self, parent=None) -> int:
        return len(self.most_common_tags)

    def data(self, index, role=None) -> tuple[str, int] | str:
        tag, count = self.most_common_tags[index.row()]
        if role == Qt.ItemDataRole.UserRole:
            return tag, count
        if role == Qt.ItemDataRole.DisplayRole:
            return f'{tag} ({count})'
        if role == Qt.ItemDataRole.EditRole:
            return tag

    def flags(self, index) -> Qt.ItemFlag:
        """Make the tags editable."""
        return (Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
                | Qt.ItemFlag.ItemIsEnabled)

    def setData(self, index, value: str,
                role=Qt.ItemDataRole.EditRole) -> bool:
        new_tag = value
        if not new_tag or role != Qt.ItemDataRole.EditRole:
            return False
        # The commit can land while a captioning run has deferred the view
        # reset: apply it first so the selected rows (and the edited one)
        # still map to the tags the user was looking at.
        self.flush_view_reset()
        old_tag = self.data(index, Qt.ItemDataRole.EditRole)
        if new_tag == old_tag:
            return False
        selected_indices = self.all_tags_list.selectedIndexes()
        old_tags = []
        old_tags_count = 0
        for selected_index in selected_indices:
            old_tag, old_tag_count = selected_index.data(
                Qt.ItemDataRole.UserRole)
            old_tags.append(old_tag)
            old_tags_count += old_tag_count
        # The count is how many images use the selected tags (the
        # per-image counts), so it names the images, not the instances.
        question = 'Rename '
        if len(old_tags) < 10:
            quoted_tags = [f'"{tag}"' for tag in old_tags]
            question += (f'{pluralize("tag", len(old_tags))} '
                         f'{list_with_and(quoted_tags)} ')
        else:
            question += f'{len(old_tags)} tags '
        question += (f'to "{new_tag}" on {old_tags_count} '
                     f'{pluralize("image", old_tags_count)}?')
        reply = get_confirmation_dialog_reply(
            title=f'Rename {pluralize("Tag", len(old_tags))}',
            question=question)
        if reply == QMessageBox.StandardButton.Yes:
            self.tags_renaming_requested.emit(old_tags, new_tag)
            return True
        return False

    @Slot()
    def count_tags(self, images: list[Image]):
        # The count of a tag is how many of the loaded images use it —
        # the same quantity the `tag:` filter counts in the Images pane:
        # an image that stores the tag twice is still one image, so each
        # image's tags are counted once each. `dict.fromkeys` dedupes
        # case-sensitively (like the rest of the counter) while keeping
        # the image's tag order, so `most_common_tags` ties still break
        # in first-seen order.
        self.tag_counter.clear()
        for image in images:
            self.tag_counter.update(dict.fromkeys(image.tags, 1))
        self.most_common_tags = self.tag_counter.most_common()
        self._notify_all_tags_view()

    def apply_tag_delta(self, old_tags: list[str], new_tags: list[str]):
        """
        Update the tag counts for one image's tags changing (from
        `old_tags` to `new_tags`) without recounting every image. Used for
        the per-caption path, where a single image is updated and a full
        recount would be O(all images x tags). The image contributes one
        count to each tag it has (see `count_tags`), so only the tags the
        image gained or lost change the counter — a tag repeated on the
        image is adjusted once, not per occurrence. `count > 0` rather
        than `count` on purpose: a tag the counter does not hold (a
        `Counter` returns 0 for it) would otherwise be stored with a count
        of -1, and `del` of a missing key is a no-op for `Counter`, so an
        out-of-sync counter recovers instead of drifting negative.
        """
        for tag in set(old_tags) - set(new_tags):
            count = self.tag_counter[tag] - 1
            if count > 0:
                self.tag_counter[tag] = count
            else:
                del self.tag_counter[tag]
        self.tag_counter.update(set(new_tags) - set(old_tags))
        self.most_common_tags = self.tag_counter.most_common()
        self._notify_all_tags_view()
