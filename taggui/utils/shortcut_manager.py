"""Central keyboard-shortcut bindings for the whole application.

Every user-facing shortcut lives here. `DEFAULT_SHORTCUT_SPECS` is the single
source of truth for the binding ids, their dialog labels and their default
sequences, and `ShortcutManager` owns the binding machinery: it registers the
targets (menu / image-list `QAction`s and the window-wide navigation / focus /
zoom / pan handlers), resolves the configured sequences (the `keyboard_shortcuts`
QSettings key), applies them, persists user changes and resets them. The
Keyboard Shortcuts dialog (`dialogs/keyboard_shortcuts_dialog.py`) is just one
caller of this API, so bindings can be changed and reset dynamically from
anywhere in the app.

Qt-only imports: this module is imported at app startup by the main window,
so it must never pull in the heavy ML libraries.
"""
from dataclasses import dataclass

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QAction, QKeySequence, QShortcut

from utils.settings import get_settings


@dataclass(frozen=True)
class ShortcutSpec:
    """One keyboard binding: its stable id (the persisted key), the label
    shown in the Keyboard Shortcuts dialog, and its default key sequences
    (an empty tuple means unbound by default — the user can still bind it)."""

    id: str
    label: str
    defaults: tuple[str, ...]


# The complete binding catalog, ordered for the dialog (menus, then the
# Images pane, then the window-wide navigation / zoom / pan / focus
# shortcuts). The labels match the action texts so the menus and the dialog
# agree. This tuple is the only place defaults are declared.
DEFAULT_SHORTCUT_SPECS: tuple[ShortcutSpec, ...] = (
    # File menu.
    ShortcutSpec('load_directory', 'Load Directory...', ('Ctrl+L',)),
    ShortcutSpec('reload_directory', 'Reload Directory',
                 ('Ctrl+Shift+L', 'F5')),
    ShortcutSpec('settings', 'Settings...', ('Ctrl+Alt+S',)),
    ShortcutSpec('exit', 'Exit', ('Ctrl+W',)),
    # Edit menu.
    ShortcutSpec('undo', 'Undo', ('Ctrl+Z',)),
    ShortcutSpec('redo', 'Redo', ('Ctrl+Y',)),
    ShortcutSpec('find_replace', 'Find and Replace...', ('Ctrl+R',)),
    ShortcutSpec('batch_reorder_tags', 'Batch Reorder Tags...', ('Ctrl+B',)),
    ShortcutSpec('remove_duplicate_tags', 'Remove Duplicate Tags',
                 ('Ctrl+D',)),
    ShortcutSpec('remove_empty_tags', 'Remove Empty Tags', ('Ctrl+E',)),
    # Tools menu.
    ShortcutSpec('export_images', 'Export Images...', ('Ctrl+Shift+E',)),
    # No default: Ctrl+Shift+E belongs to Export Images; the user can bind
    # it in the dialog. The action is disabled in text-file storage mode
    # (see `MainWindow._update_write_text_files_action`).
    ShortcutSpec('write_text_files', 'Write Text Files...', ()),
    # No default: the natural candidates (Ctrl+D, Ctrl+Shift+D) are taken or
    # reserved; the user can bind it in the dialog.
    ShortcutSpec('find_duplicates', 'Find Duplicates...', ()),
    # Images pane (context-menu / view actions).
    ShortcutSpec('select_all_images', 'Select All Images', ('Ctrl+A',)),
    ShortcutSpec('invert_selection', 'Invert Selection', ('Ctrl+I',)),
    ShortcutSpec('copy_tags', 'Copy Tags', ('Ctrl+C',)),
    ShortcutSpec('paste_tags', 'Paste Tags', ('Ctrl+V',)),
    ShortcutSpec('delete_tags', 'Delete Tags', ('Ctrl+Shift+Del',)),
    ShortcutSpec('delete_description', 'Delete Description',
                 ('Ctrl+Shift+Backspace',)),
    ShortcutSpec('copy_file_name', 'Copy File Name', ('Ctrl+Alt+C',)),
    ShortcutSpec('copy_path', 'Copy Path', ('Ctrl+Shift+C',)),
    ShortcutSpec('move_images', 'Move Images to...', ('Ctrl+M',)),
    ShortcutSpec('copy_images', 'Copy Images to...', ('Ctrl+Shift+M',)),
    ShortcutSpec('delete_images', 'Delete Images', ('Ctrl+Del',)),
    ShortcutSpec('select_duplicates', 'Select Duplicates', ()),
    ShortcutSpec('delete_duplicates', 'Delete Duplicates...', ()),
    ShortcutSpec('open_image', 'Open Image in Default App', ('Ctrl+O',)),
    ShortcutSpec('open_in_folder', 'Open In Folder', ('Ctrl+Shift+O',)),
    # Window-wide image navigation.
    ShortcutSpec('go_to_previous_image', 'Go to Previous Image',
                 ('Ctrl+Up',)),
    ShortcutSpec('go_to_next_image', 'Go to Next Image', ('Ctrl+Down',)),
    ShortcutSpec('jump_to_first_untagged_image',
                 'Jump to First Untagged Image', ('Ctrl+J',)),
    # Preview zoom / pan (single image or grid).
    ShortcutSpec('reset_image_zoom', 'Reset Image Zoom', ('Ctrl+0',)),
    # `+` is the shifted `=` key, so both are registered by default;
    # otherwise the user must hold Shift to zoom in.
    ShortcutSpec('zoom_in', 'Zoom In', ('Ctrl++', 'Ctrl+=')),
    ShortcutSpec('zoom_out', 'Zoom Out', ('Ctrl+-',)),
    ShortcutSpec('pan_image_left', 'Pan Image Left', ('Alt+Left',)),
    ShortcutSpec('pan_image_right', 'Pan Image Right', ('Alt+Right',)),
    ShortcutSpec('pan_image_up', 'Pan Image Up', ('Alt+Up',)),
    ShortcutSpec('pan_image_down', 'Pan Image Down', ('Alt+Down',)),
    # Focus jumps into the panes.
    ShortcutSpec('focus_image_list_filter', 'Focus Images Filter Box',
                 ('Alt+F',)),
    ShortcutSpec('focus_add_tag_box', 'Focus Add Tag Box', ('Alt+A',)),
    ShortcutSpec('focus_image_tags_list', 'Focus Image Tags List',
                 ('Alt+I',)),
    ShortcutSpec('focus_all_tags_search', 'Focus All Tags Search Box',
                 ('Alt+S',)),
    ShortcutSpec('focus_auto_caption_button', 'Focus Auto-Caption Button',
                 ('Alt+C',)),
)


def normalize_shortcut_sequences(value) -> list[str]:
    """Normalize a stored or default shortcut value into a list of
    key-sequence strings.

    Accepts a single string (possibly empty), a list/tuple of strings, or
    None. Empty entries are dropped and duplicates removed while the original
    order is preserved. This keeps the rest of the code able to treat a single
    binding and multiple bindings uniformly, and tolerates the way QSettings
    can hand a one-element list back as a plain string.
    """
    if value is None:
        return []
    if isinstance(value, str):
        candidates = [value]
    elif isinstance(value, (list, tuple)):
        candidates = list(value)
    else:
        return []
    sequences = []
    for candidate in candidates:
        text = str(candidate).strip()
        if text and text not in sequences:
            sequences.append(text)
    return sequences


def resolve_shortcut_sequences(
        shortcut_specs: list[ShortcutSpec],
        configured_shortcuts: dict[str, object]) -> dict[str, list[str]]:
    """Return the key sequences each action actually uses: the user's saved
    choice, or else the default. A default that reuses a key the user assigned
    to another action (e.g. a default added in a later version) is dropped,
    because Qt treats a key bound to two actions as ambiguous and then neither
    one fires. The user's own choice always wins."""

    def portable(sequence: str) -> str:
        return QKeySequence(sequence).toString(
            QKeySequence.SequenceFormat.PortableText)

    user_claimed_keys = {
        portable(sequence)
        for spec in shortcut_specs
        if spec.id in configured_shortcuts
        for sequence in normalize_shortcut_sequences(
            configured_shortcuts[spec.id])}
    resolved = {}
    for spec in shortcut_specs:
        if spec.id in configured_shortcuts:
            resolved[spec.id] = normalize_shortcut_sequences(
                configured_shortcuts[spec.id])
        else:
            resolved[spec.id] = [
                sequence for sequence
                in normalize_shortcut_sequences(spec.defaults)
                if portable(sequence) not in user_claimed_keys]
    return resolved


class ShortcutManager(QObject):
    """Owns every keyboard binding and applies them to the app's widgets.

    Two kinds of targets are registered:

    - **Actions** (`register_action`): `QAction`s (menu / Images-pane
      actions). They support multiple sequences natively via `setShortcuts`.
    - **Window-wide shortcuts** (`register_global`): the handlers of the
      navigation / focus / zoom / pan bindings. A `QShortcut` holds a single
      key, so the manager creates the primary `QShortcut` and a supplemental
      one per extra sequence (both wired to the same handlers); old
      supplementals are discarded on every apply, so repeated applies never
      accumulate.

    The configured sequences live in the `keyboard_shortcuts` QSettings key
    (a dict of id -> sequence strings). `apply()` resolves them — the user's
    choice wins, and a default that reuses a key the user assigned to another
    action is dropped (Qt treats a key bound to two actions as ambiguous and
    then neither fires) — pushes them to the targets, and emits `applied` so
    the main window can follow (menu layout, the text-box shortcut remover).

    The `QShortcut` objects are parented to this manager's parent (the main
    window), which is what gives them the window-wide shortcut context.
    """

    applied = Signal()

    def __init__(self, parent=None, settings: QSettings | None = None):
        super().__init__(parent)
        self._settings = (settings if settings is not None
                          else get_settings())
        # id -> the registered QAction / the handlers of the window-wide
        # binding; id -> the primary QShortcut; id -> the supplemental
        # QShortcuts of the last apply.
        self._actions: dict[str, QAction] = {}
        self._global_handlers: dict[str, list] = {}
        self._primary_qshortcuts: dict[str, QShortcut] = {}
        self._extra_qshortcuts: dict[str, list[QShortcut]] = {}

    def register_action(self, shortcut_id: str, action: QAction) -> None:
        """Register a `QAction` (menu / Images-pane action) as a binding."""
        self._actions[shortcut_id] = action

    def register_global(self, shortcut_id: str, *handlers) -> None:
        """Register a window-wide binding: `handlers` are the slots the
        manager-created `QShortcut`s activate. The `QShortcut` objects are
        created on the first `apply()` (an unbound binding creates none)."""
        self._global_handlers[shortcut_id] = list(handlers)

    def registered_ids(self) -> set[str]:
        """Every shortcut id registered with this manager (actions and
        window-wide bindings)."""
        return set(self._actions) | set(self._global_handlers)

    def specs(self) -> list[ShortcutSpec]:
        """The binding catalog (ids, labels, defaults)."""
        return list(DEFAULT_SHORTCUT_SPECS)

    def configured(self) -> dict[str, object]:
        """The user's saved bindings (id -> sequence strings). A stored value
        that is not a dict degrades to "no customizations" (it never crashes
        startup over a corrupted settings entry)."""
        configured = self._settings.value('keyboard_shortcuts',
                                          defaultValue={})
        if not isinstance(configured, dict):
            return {}
        return configured

    def resolved(self) -> dict[str, list[str]]:
        """The sequences each binding actually uses: the user's saved choice,
        or else the default (minus defaults that reuse a key the user assigned
        to another action). Configured ids that are not in the catalog pass
        through normalized (forward compatibility)."""
        configured = self.configured()
        resolved = resolve_shortcut_sequences(DEFAULT_SHORTCUT_SPECS,
                                              configured)
        for shortcut_id, value in configured.items():
            if shortcut_id not in resolved:
                resolved[shortcut_id] = normalize_shortcut_sequences(value)
        return resolved

    def apply(self) -> None:
        """Push the resolved sequences to every registered target, then emit
        `applied`."""
        sequences_by_id = self.resolved()
        for shortcut_id, sequence_strings in sequences_by_id.items():
            key_sequences = [QKeySequence(sequence)
                             for sequence in sequence_strings]
            action = self._actions.get(shortcut_id)
            if action is not None:
                action.setShortcuts(key_sequences)
            elif shortcut_id in self._global_handlers:
                self._apply_global(shortcut_id, key_sequences)
        self.applied.emit()

    def save(self, values: dict[str, list[str]]) -> None:
        """Persist the user's bindings and apply them.

        Only the bindings that actually differ from their catalog default are
        written to the `keyboard_shortcuts` setting, so a binding the user left
        at its default is not frozen as an explicit choice: it keeps following
        the default and picks up default changes on upgrade. Custom sequences,
        explicit clears (empty lists) and ids the catalog does not know are
        persisted.
        """
        defaults_by_id = {spec.id: normalize_shortcut_sequences(spec.defaults)
                          for spec in DEFAULT_SHORTCUT_SPECS}
        overrides = {}
        for shortcut_id, sequences in values.items():
            normalized = normalize_shortcut_sequences(sequences)
            default = defaults_by_id.get(shortcut_id)
            if default is None or normalized != default:
                overrides[shortcut_id] = normalized
        self._settings.setValue('keyboard_shortcuts', overrides)
        self.apply()

    def reset_binding(self, shortcut_id: str) -> None:
        """Drop one binding's user entry (it falls back to its default,
        conflict rules included) and apply."""
        configured = self.configured()
        if shortcut_id in configured:
            del configured[shortcut_id]
            self._settings.setValue('keyboard_shortcuts', configured)
        self.apply()

    def reset_all(self) -> None:
        """Drop every user binding (all defaults again) and apply."""
        self._settings.remove('keyboard_shortcuts')
        self.apply()

    def sequences_for(self, shortcut_id: str) -> list[QKeySequence]:
        """The resolved sequences of one binding, as `QKeySequence`s."""
        return [QKeySequence(sequence)
                for sequence in self.resolved().get(shortcut_id, [])]

    def _make_qshortcut(self, sequence: QKeySequence) -> QShortcut:
        # The QShortcut's parent decides its window: the window-wide context
        # needs a widget parent (the main window), the same place the
        # shortcuts used to be created. Without a parent (unit tests), fall
        # back to the manager itself so the object still exists.
        return QShortcut(sequence,
                         self.parent() if self.parent() is not None else self)

    def _apply_global(self, shortcut_id: str,
                      key_sequences: list[QKeySequence]) -> None:
        """Bind a window-wide action to any number of key sequences.

        The first sequence is applied to the primary `QShortcut` (created on
        the first apply, wired to the registered handlers); each additional
        sequence gets its own supplemental `QShortcut` wired to the same
        handlers. Supplemental shortcuts from a previous call are discarded
        first so repeated applies don't accumulate.
        """
        handlers = self._global_handlers[shortcut_id]
        for extra_shortcut in self._extra_qshortcuts.get(shortcut_id, []):
            extra_shortcut.setKey(QKeySequence())
            extra_shortcut.setEnabled(False)
            extra_shortcut.deleteLater()
        self._extra_qshortcuts[shortcut_id] = []
        if not key_sequences:
            primary_shortcut = self._primary_qshortcuts.get(shortcut_id)
            if primary_shortcut is not None:
                primary_shortcut.setKey(QKeySequence())
            return
        primary_shortcut = self._primary_qshortcuts.get(shortcut_id)
        if primary_shortcut is None:
            primary_shortcut = self._make_qshortcut(key_sequences[0])
            for handler in handlers:
                primary_shortcut.activated.connect(handler)
            self._primary_qshortcuts[shortcut_id] = primary_shortcut
        else:
            primary_shortcut.setKey(key_sequences[0])
        for extra_sequence in key_sequences[1:]:
            extra_shortcut = self._make_qshortcut(extra_sequence)
            for handler in handlers:
                extra_shortcut.activated.connect(handler)
            self._extra_qshortcuts[shortcut_id].append(extra_shortcut)
