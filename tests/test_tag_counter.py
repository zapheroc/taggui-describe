"""
The All Tags counter (the Fix 2 / Fix 4 guard):

- `TagCounterModel.count_tags`: counts over an image list,
  `most_common_tags` ordering (count descending, ties in first-seen order)
- `TagCounterModel.apply_tag_delta`: the incremental per-caption path —
  counts move without a full recount, a tag whose count hits 0 disappears,
  repeated tags are handled per occurrence
- the All Tags view reset: immediate when idle, *deferred* (and coalesced
  into a single `flush_view_reset`) while a captioning run is in flight
- `setData` (inline rename): the confirmation dialog, the no-op cases,
  the `tags_renaming_requested` emission, and the capture-before-flush
  order when a captioning run defers the view reset
- `ProxyTagCounterModel`: the case-sensitive substring `filterAcceptsRow`
  and the `lessThan`-based sorts (frequency / name / length)

`TagCounterModel` is a plain `QAbstractListModel` — no model loading is
involved.
"""
from collections import Counter
from pathlib import Path

from PySide6.QtCore import QModelIndex, QItemSelectionModel, Qt
from PySide6.QtWidgets import QMessageBox, QListView

import models.tag_counter_model as tag_counter_model_module
from models.proxy_tag_counter_model import ProxyTagCounterModel
from models.tag_counter_model import TagCounterModel
from utils.enums import AllTagsSortBy
from utils.image import Image


def _image(tags: list[str]) -> Image:
    return Image(path=Path('x.png'), dimensions=(1, 1), tags=list(tags))


# --- count_tags ----------------------------------------------------------------


class TestCountTags:

    def test_counts_and_most_common_ordering(self, qapp):
        model = TagCounterModel()
        images = [_image(['a', 'b']), _image(['a']), _image(['c', 'c'])]
        model.count_tags(images)
        assert model.tag_counter == Counter({'c': 2, 'a': 2, 'b': 1})
        # Count descending, ties in first-seen order.
        assert model.most_common_tags == [('a', 2), ('c', 2), ('b', 1)]
        assert model.rowCount() == 3

    def test_recount_clears_the_previous_counts(self, qapp):
        model = TagCounterModel()
        model.count_tags([_image(['a'])])
        model.count_tags([_image(['b'])])
        assert model.tag_counter == Counter({'b': 1})
        assert model.most_common_tags == [('b', 1)]
        assert model.rowCount() == 1

    def test_data_roles(self, qapp):
        model = TagCounterModel()
        model.count_tags([_image(['alpha']), _image(['alpha'])])
        index = model.index(0)
        assert index.data(Qt.ItemDataRole.UserRole) == ('alpha', 2)
        assert index.data(Qt.ItemDataRole.DisplayRole) == 'alpha (2)'
        assert index.data(Qt.ItemDataRole.EditRole) == 'alpha'

    def test_flags_make_the_tags_editable(self, qapp):
        model = TagCounterModel()
        model.count_tags([_image(['a'])])
        flags = model.flags(model.index(0))
        assert flags & (Qt.ItemFlag.ItemIsSelectable
                        | Qt.ItemFlag.ItemIsEditable
                        | Qt.ItemFlag.ItemIsEnabled)


# --- apply_tag_delta (the incremental per-caption path) -------------------------


class TestApplyTagDelta:

    def _model_with(self, images: list[Image]) -> TagCounterModel:
        model = TagCounterModel()
        model.count_tags(images)
        return model

    def test_add_and_remove(self, qapp):
        model = self._model_with([_image(['a', 'b']), _image(['a'])])
        # One image loses 'b' and gains 'c'.
        model.apply_tag_delta(['a', 'b'], ['a', 'c'])
        assert model.tag_counter == Counter({'a': 2, 'c': 1})
        assert model.most_common_tags == [('a', 2), ('c', 1)]

    def test_tag_reaching_zero_disappears(self, qapp):
        model = self._model_with([_image(['a'])])
        model.apply_tag_delta(['a'], [])
        assert model.tag_counter == Counter()
        assert model.most_common_tags == []
        assert model.rowCount() == 0

    def test_repeated_tags_are_handled_per_occurrence(self, qapp):
        model = self._model_with([_image(['a', 'a', 'b'])])
        # An image that stored the tag twice loses both occurrences.
        model.apply_tag_delta(['a', 'a', 'b'], ['a'])
        assert model.tag_counter == Counter({'a': 1})

    def test_an_out_of_sync_counter_recovers(self, qapp):
        # The image's tags are not in the counter (an out-of-sync state):
        # the delta skips them instead of storing -1 or raising KeyError
        # on the `del` of a missing key, and the update restores the tag.
        model = self._model_with([_image(['a'])])
        model.tag_counter.clear()
        model.apply_tag_delta(['a', 'a'], ['a'])
        assert model.tag_counter == Counter({'a': 1})
        assert model.most_common_tags == [('a', 1)]

    def test_deltas_stack(self, qapp):
        model = self._model_with([_image(['a']), _image(['a'])])
        model.apply_tag_delta(['a'], ['b'])
        model.apply_tag_delta(['b'], ['c'])
        model.apply_tag_delta(['a'], ['c'])
        assert model.tag_counter == Counter({'c': 2})
        assert model.most_common_tags == [('c', 2)]


# --- the deferred view reset (Fix 4) ---------------------------------------------


class _SpyTagCounterModel(TagCounterModel):
    """Counts the view resets (the Python override shadows the C++ slot for
    the calls the model makes itself)."""

    def __init__(self):
        super().__init__()
        self.reset_count = 0

    def beginResetModel(self):
        self.reset_count += 1
        super().beginResetModel()

    def endResetModel(self):
        super().endResetModel()


class TestDeferViewReset:

    def test_reset_is_immediate_when_idle(self, qapp):
        model = _SpyTagCounterModel()
        model.count_tags([_image(['a'])])
        assert model.reset_count == 1
        model.apply_tag_delta(['a'], ['b'])
        assert model.reset_count == 2

    def test_updates_are_deferred_and_coalesced_into_one_flush(self, qapp):
        model = _SpyTagCounterModel()
        model.count_tags([_image(['a'])])
        assert model.reset_count == 1

        model.defer_view_reset = True
        model.apply_tag_delta(['a'], ['b'])
        model.count_tags([_image(['b']), _image(['b'])])
        # The data is fresh, but the view was not touched...
        assert model.tag_counter == Counter({'b': 2})
        assert model.most_common_tags == [('b', 2)]
        assert model.reset_count == 1
        assert model._view_reset_pending is True
        # ...and the whole run coalesces into a single flush.
        model.flush_view_reset()
        assert model.reset_count == 2
        assert model._view_reset_pending is False
        # A second flush is a no-op.
        model.flush_view_reset()
        assert model.reset_count == 2

    def test_flush_without_a_pending_reset_is_a_noop(self, qapp):
        model = _SpyTagCounterModel()
        model.count_tags([_image(['a'])])
        model.flush_view_reset()
        assert model.reset_count == 1

    def test_set_data_applies_a_pending_reset(self, qapp,
                                              stubbed_dialogs):
        model = _SpyTagCounterModel()
        model.count_tags([_image(['a'])])
        model.defer_view_reset = True
        model.apply_tag_delta(['a'], ['a', 'b'])
        assert model.reset_count == 1

        model.all_tags_list = _FakeAllTagsList(model, [0])
        assert model.setData(model.index(0), 'renamed',
                             Qt.ItemDataRole.EditRole) is True
        # The inline commit captured the selected rows first (the reset
        # clears them), then applied the deferred reset.
        assert model.reset_count == 2
        assert model._view_reset_pending is False


# --- setData (the inline rename commit) -------------------------------------------


class _FakeAllTagsList:
    """Duck for the All Tags list view: the selected source rows."""

    def __init__(self, model: TagCounterModel, rows: list[int]):
        self._model = model
        self._rows = rows

    def selectedIndexes(self):
        return [self._model.index(row, 0) for row in self._rows]


class TestSetDataRename:

    def _model(self, qapp, tags_per_image: list[list[str]],
               selected_rows: list[int]) -> TagCounterModel:
        model = TagCounterModel()
        model.count_tags([_image(tags) for tags in tags_per_image])
        model.all_tags_list = _FakeAllTagsList(model, selected_rows)
        return model

    def test_empty_value_is_rejected_without_a_dialog(
            self, qapp, stubbed_dialogs):
        model = self._model(qapp, [['alpha']], [0])
        assert model.setData(model.index(0), '',
                             Qt.ItemDataRole.EditRole) is False
        assert stubbed_dialogs == []

    def test_wrong_role_is_rejected(self, qapp, stubbed_dialogs):
        model = self._model(qapp, [['alpha']], [0])
        assert model.setData(model.index(0), 'beta',
                             Qt.ItemDataRole.DisplayRole) is False
        assert stubbed_dialogs == []

    def test_same_value_is_a_noop(self, qapp, stubbed_dialogs):
        model = self._model(qapp, [['alpha']], [0])
        renames = []
        model.tags_renaming_requested.connect(
            lambda old_tags, new_tag: renames.append((old_tags, new_tag)))
        assert model.setData(model.index(0), 'alpha',
                             Qt.ItemDataRole.EditRole) is False
        assert renames == []

    def test_accepted_rename_emits_the_old_tags_and_new_name(
            self, qapp, stubbed_dialogs):
        model = self._model(qapp, [['alpha'], ['alpha'], ['beta']], [0, 1])
        renames = []
        model.tags_renaming_requested.connect(
            lambda old_tags, new_tag: renames.append((old_tags, new_tag)))
        assert model.setData(model.index(0), 'gamma',
                             Qt.ItemDataRole.EditRole) is True
        # The selected rows are 'alpha' (2 instances) and 'beta' (1).
        assert renames == [(['alpha', 'beta'], 'gamma')]

    def test_declined_rename_changes_nothing(self, qapp, monkeypatch,
                                             stubbed_dialogs):
        monkeypatch.setattr(
            tag_counter_model_module, 'get_confirmation_dialog_reply',
            lambda title, question: QMessageBox.StandardButton.No)
        model = self._model(qapp, [['alpha']], [0])
        renames = []
        model.tags_renaming_requested.connect(
            lambda old_tags, new_tag: renames.append((old_tags, new_tag)))
        assert model.setData(model.index(0), 'beta',
                             Qt.ItemDataRole.EditRole) is False
        assert renames == []

    def test_question_text_lists_the_selected_tags(self, qapp, monkeypatch,
                                                   stubbed_dialogs):
        recorded = []

        def confirm(title, question):
            recorded.append((title, question))
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(tag_counter_model_module,
                            'get_confirmation_dialog_reply', confirm)
        model = self._model(qapp, [['alpha', 'beta'], ['alpha']], [0, 1])
        assert model.setData(model.index(0), 'gamma',
                             Qt.ItemDataRole.EditRole) is True
        title, question = recorded[0]
        # `pluralize` only adds the 's' — the count is not in the title.
        assert title == 'Rename Tags'
        # The count is only part of the "instances" half of the question;
        # the tag listing is just the pluralized word plus the names.
        assert question == ('Rename 3 instances of tags "alpha" and "beta" '
                            'to "gamma"?')

    def test_question_text_collapses_long_selections(self, qapp, monkeypatch,
                                                     stubbed_dialogs):
        recorded = []

        def confirm(title, question):
            recorded.append((title, question))
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(tag_counter_model_module,
                            'get_confirmation_dialog_reply', confirm)
        # 12 distinct tags, one instance each, all selected.
        tags = [f'tag{i:02d}' for i in range(12)]
        model = self._model(qapp, [tags], list(range(12)))
        assert model.setData(model.index(0), 'gamma',
                             Qt.ItemDataRole.EditRole) is True
        # 10 or more selected tags: no per-tag listing.
        assert recorded[0][0] == 'Rename Tags'
        assert recorded[0][1] == 'Rename 12 instances of 12 tags to "gamma"?'


class TestSetDataRenameDuringADeferredReset:
    """The inline rename commit landing while a captioning run has deferred
    the view reset. The reset clears the real list view's selection, so the
    commit must capture the edited row's old tag and the selected tags
    BEFORE flushing (the order the All Tags list's handlers use, see
    `all_tags_editor.py`). Reading the selection after the flush saw
    nothing and aborted the rename with an IndexError in `list_with_and`."""

    def test_rename_sees_the_selection_the_reset_would_clear(
            self, qapp, monkeypatch, stubbed_dialogs):
        recorded = []

        def confirm(title, question):
            recorded.append((title, question))
            return QMessageBox.StandardButton.Yes

        monkeypatch.setattr(tag_counter_model_module,
                            'get_confirmation_dialog_reply', confirm)
        model = TagCounterModel()
        model.count_tags([_image(['alpha', 'beta']), _image(['alpha'])])
        # The real view stack: the source model behind the real proxy, in a
        # real list view (the commit path the delegate drives).
        proxy = ProxyTagCounterModel(model)
        view = QListView()
        view.setModel(proxy)
        view.show()
        model.all_tags_list = view
        # A captioning run is in flight: the delta updates the counts and
        # defers the view reset.
        model.defer_view_reset = True
        model.apply_tag_delta(['alpha', 'beta'], ['alpha', 'beta', 'gamma'])
        assert model._view_reset_pending is True
        # The user has the edited row selected (the inline editor's row is
        # selected when its commit lands).
        view.selectionModel().select(proxy.index(0, 0),
                                     QItemSelectionModel.SelectionFlag
                                     .ClearAndSelect)
        assert view.selectedIndexes()
        renames = []
        model.tags_renaming_requested.connect(
            lambda old_tags, new_tag: renames.append((old_tags, new_tag)))
        # The commit goes through the proxy, as the delegate's commit path
        # does (the proxy maps it to the source model's `setData`).
        assert proxy.setData(proxy.index(0, 0), 'deltatag',
                             Qt.ItemDataRole.EditRole) is True
        # The selected tag survived the reset that cleared the selection.
        assert renames == [(['alpha'], 'deltatag')]
        assert recorded[0] == ('Rename Tag',
                               'Rename 2 instances of tag "alpha" '
                               'to "deltatag"?')
        # The flush applied the pending reset — and with it the selection.
        assert model._view_reset_pending is False
        assert view.selectedIndexes() == []


# --- ProxyTagCounterModel ----------------------------------------------------------


class TestProxyTagCounterModel:

    def _model(self, qapp, tags_per_image: list[list[str]]) -> TagCounterModel:
        model = TagCounterModel()
        model.count_tags([_image(tags) for tags in tags_per_image])
        return model

    def test_no_filter_shows_everything(self, qapp):
        model = self._model(qapp, [['alpha'], ['beta']])
        proxy = ProxyTagCounterModel(model)
        assert proxy.rowCount() == 2
        assert [proxy.filterAcceptsRow(row, QModelIndex())
                for row in range(2)] == [True, True]

    def test_filter_is_a_case_sensitive_substring(self, qapp):
        model = self._model(qapp, [['alpha'], ['beta']])
        proxy = ProxyTagCounterModel(model)
        proxy.filter = 'alp'
        assert [proxy.filterAcceptsRow(row, QModelIndex())
                for row in range(2)] == [True, False]
        # fnmatchcase: the match is case-sensitive.
        proxy.filter = 'ALP'
        assert [proxy.filterAcceptsRow(row, QModelIndex())
                for row in range(2)] == [False, False]

    def test_sort_by_name(self, qapp):
        model = self._model(qapp, [['ccc'], ['bb', 'bb'], ['a', 'a', 'a']])
        # most_common: a (3), bb (2), ccc (1) — not the name order.
        proxy = ProxyTagCounterModel(model)
        proxy.sort_by = AllTagsSortBy.NAME
        proxy.sort(0, Qt.SortOrder.AscendingOrder)
        assert [proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
                for row in range(3)] == ['a', 'bb', 'ccc']

    def test_sort_by_frequency(self, qapp):
        model = self._model(qapp, [['ccc'], ['bb', 'bb'], ['a', 'a', 'a']])
        proxy = ProxyTagCounterModel(model)
        proxy.sort_by = AllTagsSortBy.FREQUENCY
        proxy.sort(0, Qt.SortOrder.AscendingOrder)
        assert [proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
                for row in range(3)] == ['ccc', 'bb', 'a']

    def test_sort_by_length(self, qapp):
        model = self._model(qapp, [['ccc'], ['bb', 'bb'], ['a', 'a', 'a']])
        proxy = ProxyTagCounterModel(model)
        proxy.sort_by = AllTagsSortBy.LENGTH
        proxy.sort(0, Qt.SortOrder.AscendingOrder)
        assert [proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
                for row in range(3)] == ['a', 'bb', 'ccc']

    def test_sort_descending(self, qapp):
        model = self._model(qapp, [['ccc'], ['bb', 'bb'], ['a', 'a', 'a']])
        proxy = ProxyTagCounterModel(model)
        proxy.sort_by = AllTagsSortBy.NAME
        proxy.sort(0, Qt.SortOrder.DescendingOrder)
        assert [proxy.index(row, 0).data(Qt.ItemDataRole.EditRole)
                for row in range(3)] == ['ccc', 'bb', 'a']
