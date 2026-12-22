"""
The central keyboard-shortcut bindings (`utils/shortcut_manager.py`) and the
Keyboard Shortcuts bindings page (`dialogs/keyboard_shortcuts_dialog.py`).

The manager is pure logic — the resolution rules (user choice wins, a default
that reuses a user-claimed key is dropped), the `keyboard_shortcuts`
persistence, the apply to `QAction`s and the window-wide `QShortcut`s — and
is unit-tested without a window. The integration tests drive a real
`MainWindow` (the `main_window` fixture) to prove every catalog binding is
registered, that rebinding updates the actions and the text-box shortcut
remover, and that a rebound hotkey actually fires.
"""
from PySide6.QtCore import QKeyCombination, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QMessageBox

from dialogs.keyboard_shortcuts_dialog import (KeyboardShortcutsDialog,
                                               ShortcutEditList)
from dialogs.settings_dialog import SettingsDialog
from utils.shortcut_manager import (ShortcutManager, ShortcutSpec,
                                    normalize_shortcut_sequences,
                                    resolve_shortcut_sequences)

from tests.helpers import make_image

# Small synthetic catalog for the dialog unit tests (the real one is covered
# through the MainWindow integration tests).
SYNTHETIC_SPECS = [
    ShortcutSpec('one', 'One', ('Ctrl+1',)),
    ShortcutSpec('two', 'Two', ('Ctrl+2',)),
    ShortcutSpec('unbound', 'Unbound', ()),
]


def _sequences(action) -> list[str]:
    """The action's shortcut strings, in order."""
    return [sequence.toString() for sequence in action.shortcuts()]


# --- `normalize_shortcut_sequences` -------------------------------------------

def test_normalize_handles_the_qsettings_value_shapes():
    # None / empty -> no bindings.
    assert normalize_shortcut_sequences(None) == []
    assert normalize_shortcut_sequences('') == []
    # A single string (QSettings can hand a one-element list back as one).
    assert normalize_shortcut_sequences('Ctrl+Z') == ['Ctrl+Z']
    # Lists and tuples, empties dropped, duplicates removed, order kept.
    assert normalize_shortcut_sequences(['Ctrl+Z', '']) == ['Ctrl+Z']
    assert normalize_shortcut_sequences(('Ctrl+A', 'Ctrl+B', 'Ctrl+A')) == \
        ['Ctrl+A', 'Ctrl+B']
    assert normalize_shortcut_sequences([' Ctrl+Z ', 'Ctrl+Z']) == ['Ctrl+Z']
    # Anything else -> nothing.
    assert normalize_shortcut_sequences(42) == []


# --- `resolve_shortcut_sequences` ---------------------------------------------

def test_resolve_user_choice_wins_over_the_default():
    resolved = resolve_shortcut_sequences(
        SYNTHETIC_SPECS, {'one': ['Ctrl+Shift+1']})
    assert resolved['one'] == ['Ctrl+Shift+1']
    # Untouched ids keep their defaults.
    assert resolved['two'] == ['Ctrl+2']
    assert resolved['unbound'] == []


def test_resolve_drops_a_default_that_reuses_a_user_claimed_key():
    # The user claimed Ctrl+2 for 'one'; 'two's default must not collide
    # (Qt would treat the key as ambiguous and neither action would fire).
    resolved = resolve_shortcut_sequences(
        SYNTHETIC_SPECS, {'one': ['Ctrl+2']})
    assert resolved['one'] == ['Ctrl+2']
    assert resolved['two'] == []


def test_resolve_never_drops_a_user_entry():
    # Even a user entry that collides with another action's default stays —
    # the save-time duplicate check is what guards against that, not resolve.
    resolved = resolve_shortcut_sequences(
        SYNTHETIC_SPECS, {'two': ['Ctrl+1']})
    assert resolved['two'] == ['Ctrl+1']
    assert resolved['one'] == []  # 'one's default was dropped (user claimed it)


# --- ShortcutManager: catalog and apply ---------------------------------------

def test_specs_are_unique_and_returned_as_a_copy():
    manager = ShortcutManager()
    specs = manager.specs()
    assert len({spec.id for spec in specs}) == len(specs)
    # Mutating the returned list must not touch the catalog.
    specs.append(ShortcutSpec('extra', 'Extra', ('Ctrl+9',)))
    assert manager.specs() != specs


def test_apply_pushes_the_defaults_to_the_actions():
    manager = ShortcutManager()
    action = QAction('Undo')
    manager.register_action('undo', action)
    manager.apply()
    assert _sequences(action) == ['Ctrl+Z']


def test_save_persists_and_a_second_manager_resolves_it(settings):
    first = ShortcutManager(settings=settings)
    action = QAction('Undo')
    first.register_action('undo', action)
    first.save({'undo': ['Ctrl+Shift+Z']})
    assert settings.contains('keyboard_shortcuts')
    # A second manager over the same settings sees the saved binding.
    second = ShortcutManager(settings=settings)
    second_action = QAction('Undo')
    second.register_action('undo', second_action)
    second.apply()
    assert _sequences(second_action) == ['Ctrl+Shift+Z']
    assert second.resolved()['undo'] == ['Ctrl+Shift+Z']


def test_save_persists_only_overrides_so_untouched_bindings_follow_defaults(
        settings, monkeypatch):
    """The upgrade guarantee: saving custom bindings must not freeze the ones
    left at their default, so they keep following the default — including a
    default a later version changes."""
    import utils.shortcut_manager as shortcut_manager_module
    manager = ShortcutManager(settings=settings)
    # 'undo' is customized, 'redo' is left at its default, 'copy_tags' is
    # explicitly cleared.
    manager.save({'undo': ['Ctrl+Shift+Z'], 'redo': ['Ctrl+Y'],
                  'copy_tags': []})
    # Only the custom binding and the explicit clear are persisted; 'redo'
    # (equal to its default) is omitted.
    assert manager.configured() == {'undo': ['Ctrl+Shift+Z'],
                                    'copy_tags': []}
    # Simulate a later version that changes 'redo's default.
    new_specs = tuple(
        ShortcutSpec('redo', 'Redo', ('Ctrl+Shift+Y',))
        if spec.id == 'redo' else spec
        for spec in shortcut_manager_module.DEFAULT_SHORTCUT_SPECS)
    monkeypatch.setattr(shortcut_manager_module, 'DEFAULT_SHORTCUT_SPECS',
                        new_specs)
    # 'redo' was never frozen, so it now follows the changed default; the
    # customized 'undo' and the cleared 'copy_tags' keep their saved values.
    assert manager.resolved()['redo'] == ['Ctrl+Shift+Y']
    assert manager.resolved()['undo'] == ['Ctrl+Shift+Z']
    assert manager.resolved()['copy_tags'] == []


def test_cleared_binding_stays_unbound(settings):
    # An explicitly empty binding list persists (and must not fall back to
    # the default): the user cleared the binding on purpose.
    manager = ShortcutManager(settings=settings)
    action = QAction('Undo')
    manager.register_action('undo', action)
    manager.save({'undo': []})
    reloaded = ShortcutManager(settings=settings)
    reloaded_action = QAction('Undo')
    reloaded.register_action('undo', reloaded_action)
    reloaded.apply()
    assert _sequences(reloaded_action) == []


def test_reset_binding_and_reset_all(settings):
    manager = ShortcutManager(settings=settings)
    undo_action = QAction('Undo')
    copy_action = QAction('Copy Tags')
    manager.register_action('undo', undo_action)
    manager.register_action('copy_tags', copy_action)
    manager.save({'undo': ['Ctrl+Shift+Z'], 'copy_tags': ['Ctrl+Shift+T']})
    manager.reset_binding('undo')
    # The reset binding is back to its default; the other stays customized.
    assert _sequences(undo_action) == ['Ctrl+Z']
    assert _sequences(copy_action) == ['Ctrl+Shift+T']
    manager.reset_all()
    assert _sequences(copy_action) == ['Ctrl+C']
    assert not settings.contains('keyboard_shortcuts')


def test_non_dict_setting_degrades_to_no_customizations(settings):
    settings.setValue('keyboard_shortcuts', 'not-a-dict')
    manager = ShortcutManager(settings=settings)
    assert manager.configured() == {}
    action = QAction('Undo')
    manager.register_action('undo', action)
    # Must not crash: the defaults apply instead.
    manager.apply()
    assert _sequences(action) == ['Ctrl+Z']


def test_configured_ids_outside_the_catalog_pass_through(settings):
    # Forward compatibility: a saved binding for an id the catalog does not
    # know (e.g. saved by a newer version) survives normalization, and apply
    # never crashes over it (the manager simply has no target for it).
    manager = ShortcutManager(settings=settings)
    manager.save({'future_action': ['Ctrl+F9', 'Ctrl+F9', '']})
    assert manager.resolved()['future_action'] == ['Ctrl+F9']
    manager.apply()


def test_sequences_for_returns_the_resolved_sequences(settings):
    manager = ShortcutManager(settings=settings)
    manager.save({'zoom_in': ['Ctrl+Shift+I', 'Ctrl+=']})
    assert [sequence.toString()
            for sequence in manager.sequences_for('zoom_in')] == \
        ['Ctrl+Shift+I', 'Ctrl+=']
    assert manager.sequences_for('no-such-id') == []


# --- ShortcutManager: window-wide bindings ------------------------------------

def test_global_binding_creates_primary_and_supplementals(settings):
    manager = ShortcutManager(settings=settings)
    manager.register_global('zoom_in', lambda: None)
    manager.save({'zoom_in': ['Ctrl++', 'Ctrl+=', 'Ctrl+Shift+I']})
    primary = manager._primary_qshortcuts['zoom_in']
    extras = manager._extra_qshortcuts['zoom_in']
    assert primary.key().toString() == 'Ctrl++'
    assert [extra.key().toString() for extra in extras] == \
        ['Ctrl+=', 'Ctrl+Shift+I']


def test_repeated_apply_does_not_accumulate_supplementals(settings):
    manager = ShortcutManager(settings=settings)
    manager.register_global('zoom_in', lambda: None)
    manager.save({'zoom_in': ['Ctrl++', 'Ctrl+=', 'Ctrl+Shift+I']})
    manager.save({'zoom_in': ['Ctrl++', 'Ctrl+=', 'Ctrl+Shift+I']})
    assert len(manager._extra_qshortcuts['zoom_in']) == 2
    # Shrinking the binding drops the surplus supplementals.
    manager.save({'zoom_in': ['Ctrl++']})
    assert manager._extra_qshortcuts['zoom_in'] == []


def test_unbinding_a_global_binding_clears_it(settings):
    manager = ShortcutManager(settings=settings)
    manager.register_global('go_to_next_image', lambda: None)
    manager.apply()
    manager.save({'go_to_next_image': []})
    primary = manager._primary_qshortcuts['go_to_next_image']
    assert primary.key().isEmpty()
    assert manager._extra_qshortcuts['go_to_next_image'] == []
    # Rebinding recreates the wiring.
    manager.save({'go_to_next_image': ['Ctrl+Down']})
    assert primary.key().toString() == 'Ctrl+Down'


def test_global_handlers_are_wired_to_every_shortcut(settings):
    # Emitting the shortcuts' `activated` signal proves the handler wiring
    # (the key-event delivery itself is Qt's job, verified by hand).
    calls = []
    manager = ShortcutManager(settings=settings)
    manager.register_global('zoom_in', lambda: calls.append('a'),
                            lambda: calls.append('b'))
    manager.save({'zoom_in': ['Ctrl++', 'Ctrl+=']})
    manager._primary_qshortcuts['zoom_in'].activated.emit()
    for extra in manager._extra_qshortcuts['zoom_in']:
        extra.activated.emit()
    assert calls == ['a', 'b', 'a', 'b']


def test_applied_signal_fires_on_every_change(settings):
    manager = ShortcutManager(settings=settings)
    emissions = []
    manager.applied.connect(lambda: emissions.append(True))
    manager.apply()
    manager.save({'undo': ['Ctrl+Shift+Z']})
    manager.reset_binding('undo')
    manager.reset_all()
    assert emissions == [True, True, True, True]


# --- MainWindow integration ----------------------------------------------------

def test_every_catalog_binding_is_registered(main_window):
    """The regression net for "bindings live in one central place": every id
    in the catalog is registered with the manager."""
    manager = main_window.shortcut_manager
    catalog_ids = {spec.id for spec in manager.specs()}
    assert catalog_ids <= manager.registered_ids()


def test_fresh_window_uses_the_default_bindings(main_window):
    window = main_window
    manager = window.shortcut_manager
    assert _sequences(window.undo_action) == ['Ctrl+Z']
    assert _sequences(window.redo_action) == ['Ctrl+Y']
    assert _sequences(window.load_directory_action) == ['Ctrl+L']
    assert _sequences(window.reload_directory_action) == \
        ['Ctrl+Shift+L', 'F5']
    assert _sequences(window.export_images_action) == ['Ctrl+Shift+E']
    # Unbound by default: the action simply has no shortcut.
    assert window.find_duplicates_action.shortcuts() == []
    view = window.image_list.list_view
    assert _sequences(view.copy_tags_action) == ['Ctrl+C']
    assert _sequences(view.delete_tags_action) == ['Ctrl+Shift+Del']
    # The window-wide zoom-in default has both `Ctrl++` and `Ctrl+=`.
    assert manager._primary_qshortcuts['zoom_in'].key().toString() == 'Ctrl++'
    assert [extra.key().toString()
            for extra in manager._extra_qshortcuts['zoom_in']] == ['Ctrl+=']
    # The text boxes start out stripping the default Undo/Redo keys.
    ctrl_z = QKeyCombination(Qt.KeyboardModifier.ControlModifier,
                             Qt.Key.Key_Z)
    ctrl_y = QKeyCombination(Qt.KeyboardModifier.ControlModifier,
                             Qt.Key.Key_Y)
    assert ctrl_z in window._text_box_shortcut_remover.shortcuts
    assert ctrl_y in window._text_box_shortcut_remover.shortcuts


def test_rebinding_undo_updates_the_action_and_the_text_box_remover(
        main_window):
    window = main_window
    window.shortcut_manager.save({'undo': ['Ctrl+Shift+Z']})
    assert _sequences(window.undo_action) == ['Ctrl+Shift+Z']
    combos = window._text_box_shortcut_remover.shortcuts
    new_combo = QKeyCombination(
        Qt.KeyboardModifier.ControlModifier
        | Qt.KeyboardModifier.ShiftModifier, Qt.Key.Key_Z)
    old_combo = QKeyCombination(Qt.KeyboardModifier.ControlModifier,
                                Qt.Key.Key_Z)
    assert new_combo in combos
    assert old_combo not in combos
    # Redo keeps its default key.
    ctrl_y = QKeyCombination(Qt.KeyboardModifier.ControlModifier,
                             Qt.Key.Key_Y)
    assert ctrl_y in combos


def test_a_bare_undo_binding_is_not_stripped_from_text_boxes(main_window):
    # The remover strips only Ctrl/Alt/Meta combinations — a bare key (e.g.
    # Backspace) must keep editing the text.
    window = main_window
    window.shortcut_manager.save({'undo': ['Backspace']})
    assert _sequences(window.undo_action) == ['Backspace']
    backspace_combo = QKeyCombination(Qt.KeyboardModifier.NoModifier,
                                      Qt.Key.Key_Backspace)
    assert backspace_combo not in window._text_box_shortcut_remover.shortcuts


def test_rebinding_an_image_list_action(main_window):
    window = main_window
    view = window.image_list.list_view
    window.shortcut_manager.save({'copy_tags': ['Ctrl+Shift+T']})
    assert _sequences(view.copy_tags_action) == ['Ctrl+Shift+T']
    window.shortcut_manager.reset_binding('copy_tags')
    assert _sequences(view.copy_tags_action) == ['Ctrl+C']


def test_select_all_is_scoped_to_the_images_pane(main_window):
    view = main_window.image_list.list_view
    assert _sequences(view.select_all_images_action) == ['Ctrl+A']
    assert view.select_all_images_action.shortcutContext() == \
        Qt.ShortcutContext.WidgetWithChildrenShortcut
    # Still the first context-menu item.
    assert view.context_menu.actions()[0] is view.select_all_images_action


def test_rebound_action_hotkey_fires(load_window_images, qtbot):
    """A rebinding is live: the new sequence fires the action window-wide."""
    window = load_window_images(lambda d: [make_image(d / 'a.png')])
    model = window.image_list_model
    model.images[0].tags = ['alpha']
    window.shortcut_manager.save({'delete_tags': ['Ctrl+Shift+X']})
    filter_box = window.image_list.filter_line_edit
    filter_box.setFocus()
    qtbot.keyClick(filter_box, Qt.Key.Key_X,
                   Qt.ControlModifier | Qt.ShiftModifier)
    # The stubbed confirmation answers Yes; the tags are cleared and the undo
    # entry records the action.
    assert model.images[0].tags == []
    assert len(model.undo_stack) == 1
    assert model.undo_stack[-1].action_name == 'Delete Tags'


def test_settings_dialog_configure_button_requests_the_dialog(main_window):
    settings_dialog = SettingsDialog(parent=main_window)
    fired = []
    settings_dialog.keyboard_shortcuts_requested.connect(
        lambda: fired.append(True))
    settings_dialog.keyboard_shortcuts_button.click()
    assert fired == [True]


def test_bindings_dialog_cancel_changes_nothing(main_window, monkeypatch):
    monkeypatch.setattr(KeyboardShortcutsDialog, 'exec',
                        lambda self: QDialog.DialogCode.Rejected)
    main_window.show_keyboard_shortcuts_dialog()
    assert not main_window.settings.contains('keyboard_shortcuts')
    assert _sequences(main_window.undo_action) == ['Ctrl+Z']


def test_bindings_dialog_save_applies_through_the_manager(main_window,
                                                           monkeypatch):
    def fake_exec(self):
        # Modify one row, then save through the real path.
        self.edit_by_shortcut_id['undo'].set_key_sequences(['Ctrl+Shift+Z'])
        self.save_shortcuts()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(KeyboardShortcutsDialog, 'exec', fake_exec)
    main_window.show_keyboard_shortcuts_dialog()
    assert main_window.settings.contains('keyboard_shortcuts')
    assert _sequences(main_window.undo_action) == ['Ctrl+Shift+Z']


def test_reset_all_via_the_manager_restores_defaults(main_window):
    window = main_window
    window.shortcut_manager.save({'undo': ['Ctrl+Shift+Z']})
    window.shortcut_manager.reset_all()
    assert _sequences(window.undo_action) == ['Ctrl+Z']
    assert not window.settings.contains('keyboard_shortcuts')


# --- KeyboardShortcutsDialog ---------------------------------------------------

def test_dialog_rows_show_configured_and_default_values():
    dialog = KeyboardShortcutsDialog(
        parent=None,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={'one': ['Ctrl+Shift+1']})
    assert dialog.edit_by_shortcut_id['one'].key_sequences() == \
        ['Ctrl+Shift+1']
    # Untouched rows show their defaults.
    assert dialog.edit_by_shortcut_id['two'].key_sequences() == ['Ctrl+2']
    assert dialog.edit_by_shortcut_id['unbound'].key_sequences() == []


def test_row_reset_and_clear_buttons():
    dialog = KeyboardShortcutsDialog(
        parent=None,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={})
    one_edit = dialog.edit_by_shortcut_id['one']
    one_edit.set_key_sequences(['Ctrl+9'])
    dialog.reset_button_by_id['one'].click()
    assert one_edit.key_sequences() == ['Ctrl+1']
    dialog.clear_button_by_id['one'].click()
    assert one_edit.key_sequences() == []


def test_add_and_remove_binding_rows():
    edit = ShortcutEditList()
    edit.set_key_sequences(['Ctrl+1', 'Ctrl+2'])
    assert edit.key_sequences() == ['Ctrl+1', 'Ctrl+2']
    # "+ Add binding" appends an (empty) row.
    edit.add_button.click()
    assert len(edit.edits) == 3
    # A row's remove button drops it; the last row always stays.
    row_widget, key_sequence_edit = edit.edits[-1]
    edit._remove_edit(row_widget, key_sequence_edit)
    assert len(edit.edits) == 2
    edit._remove_edit(*edit.edits[-1])
    assert len(edit.edits) == 1
    edit._remove_edit(*edit.edits[-1])
    assert len(edit.edits) == 1
    assert edit.key_sequences() == []


def test_reset_all_asks_for_confirmation(main_window):
    # The stubbed confirmation answers Yes: every row returns to its default.
    dialog = KeyboardShortcutsDialog(
        parent=main_window,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={})
    dialog.edit_by_shortcut_id['one'].set_key_sequences(['Ctrl+9'])
    dialog.reset_all_shortcuts()
    assert dialog.edit_by_shortcut_id['one'].key_sequences() == ['Ctrl+1']


def test_reset_all_declined_keeps_the_rows(main_window, monkeypatch):
    import dialogs.keyboard_shortcuts_dialog as dialog_module
    calls = []

    def decline(title, question):
        calls.append((title, question))
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(dialog_module, 'get_confirmation_dialog_reply',
                        decline)
    dialog = KeyboardShortcutsDialog(
        parent=main_window,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={})
    dialog.edit_by_shortcut_id['one'].set_key_sequences(['Ctrl+9'])
    dialog.reset_all_shortcuts()
    # The popup was shown and nothing changed.
    assert [title for title, _ in calls] == ['Reset All Shortcuts']
    assert dialog.edit_by_shortcut_id['one'].key_sequences() == ['Ctrl+9']


def test_duplicate_sequences_block_save(main_window, monkeypatch):
    calls = []

    def record_critical(*args, **kwargs):
        calls.append(args)
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, 'critical', record_critical)
    dialog = KeyboardShortcutsDialog(
        parent=main_window,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={})
    dialog.edit_by_shortcut_id['one'].set_key_sequences(['Ctrl+5'])
    dialog.edit_by_shortcut_id['two'].set_key_sequences(['Ctrl+5'])
    dialog.save_shortcuts()
    # The dialog stays open and the duplicate is reported.
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert len(calls) == 1
    assert calls[0][1] == 'Duplicate Shortcuts'
    assert 'Ctrl+5' in calls[0][2]


def test_get_shortcut_values_covers_every_spec():
    dialog = KeyboardShortcutsDialog(
        parent=None,
        shortcut_specs=SYNTHETIC_SPECS,
        configured_shortcuts={})
    values = dialog.get_shortcut_values()
    assert set(values) == {spec.id for spec in SYNTHETIC_SPECS}
    assert values['unbound'] == []
