import sqlite3
from pathlib import Path

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QFont, QPalette
from PySide6.QtWidgets import (QApplication, QComboBox, QDialog, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton,
                               QScrollArea, QStyle, QVBoxLayout, QWidget)

from models.image_storage import (clear_database, get_database_path,
                                  get_default_database_path, migrate_database)
from utils.settings import DEFAULT_SETTINGS, get_settings
from utils.settings_widgets import (SettingsBigCheckBox, SettingsLineEdit,
                                    SettingsSpinBox)
from utils.thumbnail_cache import clear_cache, has_cache_files
from utils.utils import get_confirmation_dialog_reply, pluralize


class SettingsSection(QFrame):
    """A card-style settings section: a centered bold title above a grid of
    setting rows, grouping the dialog's settings by similarity (like
    taggui-plus's settings menu). The card's colors are derived from the
    palette — it sits slightly above the window background in any theme —
    so no light/dark branch is needed (the app has no theme setting).
    """

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_font = QFont(self.font())
        title_font.setBold(True)
        if title_font.pointSize() > 0:
            title_font.setPointSize(title_font.pointSize() + 1)
        title_label.setFont(title_font)
        layout.addWidget(title_label)

        # Column 0: labels (right-aligned), column 1: values (left-aligned).
        # The dialog gives every section the same column-0 minimum width
        # after all sections are built, so the labels' right edges — and the
        # values' left edges — line up across sections.
        self.grid_layout = QGridLayout()
        layout.addLayout(self.grid_layout)

        window_color = self.palette().color(QPalette.ColorRole.Window)
        mid_color = self.palette().color(QPalette.ColorRole.Mid)
        # The card sits slightly above the window background — the same
        # relationship taggui-plus's hardcoded card colors have — lifted
        # further in a dark theme so it stays distinguishable.
        factor = 104 if window_color.lightness() > 50 else 112
        card_color = window_color.lighter(factor)
        self.setStyleSheet(
            f'SettingsSection {{'
            f' background-color: {card_color.name()};'
            f' border: 1px solid {mid_color.name()};'
            f' border-radius: 8px;'
            f'}}')


class SettingsDialog(QDialog):
    # Emitted when the grid page/count overlay appearance settings change so
    # an open grid preview can re-render immediately.
    variant_grid_overlay_settings_changed = Signal()
    # Emitted when the Images pane resolution-badge settings change so the
    # image list can repaint immediately.
    image_list_resolution_badge_settings_changed = Signal()
    # Emitted when the tags/descriptions storage backend changes. Carries the
    # new backend ('sqlite' or 'text'). The change is not persisted until the
    # main window has confirmed (or migrated) it, so the combo is plain and
    # the main window may revert it with `revert_storage_backend`.
    storage_backend_change_requested = Signal(str)
    # Emitted after the active database has changed in a way that makes the
    # currently loaded images' data stale: the database was cleared, or a
    # database at a new location was adopted (moved to, or already present
    # there) instead of the one that was in use. The main window re-points its
    # active storage to the new database and reloads the directory.
    database_changed_requested = Signal()
    # Emitted when the user asks to configure the keyboard shortcuts: the main
    # window opens the Keyboard Shortcuts dialog (bindings apply live, no
    # restart needed).
    keyboard_shortcuts_requested = Signal()

    def __init__(self, parent):
        super().__init__(parent)
        self.settings = get_settings()
        self.setWindowTitle('Settings')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # The grouped sections are much taller than the old single grid, so
        # they live in a scroll area (like taggui-plus's settings menu) and
        # the restart warning stays below it, visible at any scroll position.
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(scroll_area)

        content_widget = QWidget()
        scroll_area.setWidget(content_widget)
        content_layout = QVBoxLayout(content_widget)
        content_layout.setContentsMargins(20, 20, 20, 20)
        content_layout.setSpacing(12)

        # The card-style sections, in order (the tests and the label-column
        # alignment below enumerate them).
        self.sections: list[SettingsSection] = []

        def add_section(title: str) -> QGridLayout:
            """Add a card-style section and return its grid layout."""
            section = SettingsSection(title)
            self.sections.append(section)
            content_layout.addWidget(section)
            return section.grid_layout

        # Kept as variables (unlike the other row labels) so that the
        # resolution-badge appearance controls and their labels can be
        # greyed out together when the badge is switched off.
        resolution_badge_font_size_label = QLabel(
            'Resolution badge text size (pt)')
        resolution_badge_transparency_label = QLabel(
            'Resolution badge background transparency (%)')

        font_size_spin_box = SettingsSpinBox(
            key='font_size', default=DEFAULT_SETTINGS['font_size'],
            minimum=1, maximum=99)
        font_size_spin_box.valueChanged.connect(self.show_restart_warning)
        # Images that are too small cause lag, so set a minimum width.
        image_list_image_width_spin_box = SettingsSpinBox(
            key='image_list_image_width',
            default=DEFAULT_SETTINGS['image_list_image_width'],
            minimum=16, maximum=9999)
        image_list_image_width_spin_box.valueChanged.connect(
            self.show_restart_warning)
        # The resolution badge is applied live (no restart), so its controls
        # emit the change signal instead of the restart warning.
        show_resolution_badge_check_box = SettingsBigCheckBox(
            key='image_list_show_resolution_badge',
            default=DEFAULT_SETTINGS['image_list_show_resolution_badge'])
        resolution_badge_font_size_spin_box = SettingsSpinBox(
            key='image_list_resolution_badge_font_size',
            default=DEFAULT_SETTINGS['image_list_resolution_badge_font_size'],
            minimum=1, maximum=99)
        resolution_badge_transparency_spin_box = SettingsSpinBox(
            key='image_list_resolution_badge_transparency',
            default=DEFAULT_SETTINGS[
                'image_list_resolution_badge_transparency'],
            minimum=0, maximum=100)
        resolution_badge_font_size_spin_box.valueChanged.connect(
            lambda _:
            self.image_list_resolution_badge_settings_changed.emit())
        resolution_badge_transparency_spin_box.valueChanged.connect(
            lambda _:
            self.image_list_resolution_badge_settings_changed.emit())

        def update_badge_sub_settings_enabled(checked: bool):
            # Grey out the badge appearance controls when the badge is off.
            resolution_badge_font_size_spin_box.setEnabled(checked)
            resolution_badge_transparency_spin_box.setEnabled(checked)
            resolution_badge_font_size_label.setEnabled(checked)
            resolution_badge_transparency_label.setEnabled(checked)

        update_badge_sub_settings_enabled(
            show_resolution_badge_check_box.isChecked())
        show_resolution_badge_check_box.stateChanged.connect(
            lambda _: (
                update_badge_sub_settings_enabled(
                    show_resolution_badge_check_box.isChecked()),
                self.image_list_resolution_badge_settings_changed.emit()))
        self.insert_space_after_tag_separator_check_box = SettingsBigCheckBox(
            key='insert_space_after_tag_separator',
            default=DEFAULT_SETTINGS['insert_space_after_tag_separator'])
        self.insert_space_after_tag_separator_check_box.stateChanged.connect(
            self.show_restart_warning)
        tag_separator_line_edit = QLineEdit()
        tag_separator = self.settings.value(
            'tag_separator', defaultValue=DEFAULT_SETTINGS['tag_separator'],
            type=str)
        if tag_separator == '\n':
            tag_separator = r'\n'
            self.disable_insert_space_after_tag_separator_check_box()
        tag_separator_line_edit.setMaximumWidth(50)
        tag_separator_line_edit.setText(tag_separator)
        tag_separator_line_edit.textChanged.connect(
            self.handle_tag_separator_change)
        autocomplete_tags_check_box = SettingsBigCheckBox(
            key='autocomplete_tags',
            default=DEFAULT_SETTINGS['autocomplete_tags'])
        autocomplete_tags_check_box.stateChanged.connect(
            self.show_restart_warning)
        self.models_directory_line_edit = SettingsLineEdit(
            key='models_directory_path',
            default=DEFAULT_SETTINGS['models_directory_path'])
        self.models_directory_line_edit.setMinimumWidth(400)
        self.models_directory_line_edit.setClearButtonEnabled(True)
        self.models_directory_line_edit.textChanged.connect(
            self.show_restart_warning)
        models_directory_button = QPushButton('Select Directory...')
        models_directory_button.setFixedWidth(
            int(models_directory_button.sizeHint().width() * 1.3))
        models_directory_button.clicked.connect(self.set_models_directory_path)
        # The llama-server executable the llama.cpp captioning models run
        # through. Read when a model is loaded, so no restart is needed.
        self.llama_server_path_line_edit = SettingsLineEdit(
            key='llama_server_path',
            default=DEFAULT_SETTINGS['llama_server_path'])
        self.llama_server_path_line_edit.setMinimumWidth(400)
        self.llama_server_path_line_edit.setClearButtonEnabled(True)
        self.llama_server_path_line_edit.setToolTip(
            'Path to the llama-server executable the llama.cpp captioning '
            'models run through. Empty means "llama-server" on your '
            'PATH. Needs a llama.cpp build from December 2026 or newer.')
        file_types_line_edit = SettingsLineEdit(
            key='image_list_file_formats',
            default=DEFAULT_SETTINGS['image_list_file_formats'])
        file_types_line_edit.setMinimumWidth(400)
        file_types_line_edit.textChanged.connect(self.show_restart_warning)
        max_image_preview_zoom_spin_box = SettingsSpinBox(
            key='max_image_preview_zoom',
            default=DEFAULT_SETTINGS['max_image_preview_zoom'],
            minimum=1, maximum=100)
        type_to_add_tag_check_box = SettingsBigCheckBox(
            key='image_list_auto_focus_add_tag_box',
            default=DEFAULT_SETTINGS['image_list_auto_focus_add_tag_box'])
        variant_grid_view_check_box = SettingsBigCheckBox(
            key='variant_grid_view_enabled',
            default=DEFAULT_SETTINGS['variant_grid_view_enabled'])
        variant_grid_cell_cap_spin_box = SettingsSpinBox(
            key='variant_grid_cell_cap',
            default=DEFAULT_SETTINGS['variant_grid_cell_cap'],
            minimum=4, maximum=64)
        grid_overlay_font_size_spin_box = SettingsSpinBox(
            key='variant_grid_overlay_font_size',
            default=DEFAULT_SETTINGS['variant_grid_overlay_font_size'],
            minimum=1, maximum=99)
        grid_overlay_font_size_spin_box.valueChanged.connect(
            lambda _: self.variant_grid_overlay_settings_changed.emit())
        grid_overlay_transparency_spin_box = SettingsSpinBox(
            key='variant_grid_overlay_transparency',
            default=DEFAULT_SETTINGS['variant_grid_overlay_transparency'],
            minimum=0, maximum=100)
        grid_overlay_transparency_spin_box.valueChanged.connect(
            lambda _: self.variant_grid_overlay_settings_changed.emit())
        show_grid_overlay_check_box = SettingsBigCheckBox(
            key='variant_grid_overlay_show',
            default=DEFAULT_SETTINGS['variant_grid_overlay_show'])
        grid_overlay_font_size_label = QLabel(
            'Grid page/count overlay text size (pt)')
        grid_overlay_transparency_label = QLabel(
            'Grid page/count overlay background transparency (%)')

        def update_grid_overlay_sub_settings_enabled(checked: bool):
            # Grey out the overlay appearance controls when the overlay is off.
            grid_overlay_font_size_spin_box.setEnabled(checked)
            grid_overlay_transparency_spin_box.setEnabled(checked)
            grid_overlay_font_size_label.setEnabled(checked)
            grid_overlay_transparency_label.setEnabled(checked)

        update_grid_overlay_sub_settings_enabled(
            show_grid_overlay_check_box.isChecked())
        show_grid_overlay_check_box.stateChanged.connect(
            lambda _: (
                update_grid_overlay_sub_settings_enabled(
                    show_grid_overlay_check_box.isChecked()),
                self.variant_grid_overlay_settings_changed.emit()))
        # In text-file mode the tags and descriptions stay in the caption
        # files, but the same database is still used for the content hashes
        # that key the thumbnail cache and drive the duplicate detection
        # (see `TextFileStorage`).
        self.storage_backend_combo = QComboBox()
        self.storage_backend_combo.addItem('SQLite database', 'sqlite')
        self.storage_backend_combo.addItem('Text files next to images', 'text')
        storage_backend = self.settings.value(
            'storage_backend',
            defaultValue=DEFAULT_SETTINGS['storage_backend'], type=str)
        # Set the initial value before connecting, so that it does not emit
        # the change signal.
        storage_backend_index = self.storage_backend_combo.findData(
            storage_backend)
        if storage_backend_index != -1:
            self.storage_backend_combo.setCurrentIndex(
                storage_backend_index)
        self.storage_backend_combo.currentIndexChanged.connect(
            self.handle_storage_backend_change)
        database_location = self.settings.value(
            'database_path',
            defaultValue=DEFAULT_SETTINGS['database_path'], type=str)
        self.database_location_line_edit = QLineEdit()
        # The line edit shows the active location: the setting, or the
        # platform default when it is empty.
        self.database_location_line_edit.setText(
            database_location if database_location
            else str(get_default_database_path()))
        self.database_location_line_edit.setMinimumWidth(400)
        self.database_location_line_edit.setClearButtonEnabled(True)
        self.database_location_line_edit.editingFinished.connect(
            self.handle_database_location_commit)
        self.database_location_button = QPushButton('Select...')
        self.database_location_button.setFixedWidth(
            int(self.database_location_button.sizeHint().width() * 1.3))
        self.database_location_button.clicked.connect(
            self.set_database_location_path)
        # Restores the platform-default database location (the same
        # migrate/overwrite/use-existing rules apply).
        self.database_default_button = QPushButton('Default')
        self.database_default_button.setFixedWidth(
            int(self.database_default_button.sizeHint().width() * 1.3))
        self.database_default_button.clicked.connect(
            self.reset_database_location_to_default)
        clear_database_button = QPushButton('Clear Database...')
        clear_database_button.setFixedWidth(
            int(clear_database_button.sizeHint().width() * 1.3))
        clear_database_button.clicked.connect(self.handle_clear_database)
        thumbnail_cache_max_size_spin_box = SettingsSpinBox(
            key='thumbnail_cache_max_size_mb',
            default=DEFAULT_SETTINGS['thumbnail_cache_max_size_mb'],
            minimum=64, maximum=1024 * 1024)
        clear_thumbnail_cache_button = QPushButton('Clear Thumbnail Cache...')
        clear_thumbnail_cache_button.setFixedWidth(
            int(clear_thumbnail_cache_button.sizeHint().width() * 1.3))
        clear_thumbnail_cache_button.clicked.connect(
            self.handle_clear_thumbnail_cache)
        # Opens the Keyboard Shortcuts bindings page (applies live; no restart
        # needed, so no restart warning is connected to it).
        self.keyboard_shortcuts_button = QPushButton('Configure...')
        self.keyboard_shortcuts_button.setAutoDefault(False)
        self.keyboard_shortcuts_button.setFixedWidth(
            int(self.keyboard_shortcuts_button.sizeHint().width() * 1.3))
        self.keyboard_shortcuts_button.clicked.connect(
            self.keyboard_shortcuts_requested.emit)
        self._update_storage_rows_enabled()
        # The database location that is currently active. Used so that the
        # same location is not migrated again on repeated commits.
        self._last_database_location = self._effective_database_location()

        # General: the app-wide settings.
        general_layout = add_section('General')
        general_layout.addWidget(QLabel('Font size (pt)'), 0, 0,
                                 Qt.AlignmentFlag.AlignRight)
        general_layout.addWidget(font_size_spin_box, 0, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        general_layout.addWidget(QLabel('Keyboard shortcuts'), 1, 0,
                                 Qt.AlignmentFlag.AlignRight)
        general_layout.addWidget(self.keyboard_shortcuts_button, 1, 1,
                                 Qt.AlignmentFlag.AlignLeft)

        # Images pane: the list's appearance and behavior.
        images_layout = add_section('Images Pane')
        images_layout.addWidget(QLabel('File types to show in image list'),
                                0, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(file_types_line_edit, 0, 1,
                                Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(QLabel('Image width in image list (px)'),
                                1, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(image_list_image_width_spin_box, 1, 1,
                                Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(QLabel('Show resolution badge'),
                                2, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(show_resolution_badge_check_box, 2, 1,
                                Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(resolution_badge_font_size_label,
                                3, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(resolution_badge_font_size_spin_box,
                                3, 1, Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(resolution_badge_transparency_label,
                                4, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(resolution_badge_transparency_spin_box,
                                4, 1, Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(
            QLabel('Auto-focus Add Tag box when typing in Images pane'),
            5, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(type_to_add_tag_check_box, 5, 1,
                                Qt.AlignmentFlag.AlignLeft)
        images_layout.addWidget(QLabel('Max image preview zoom (x)'),
                                6, 0, Qt.AlignmentFlag.AlignRight)
        images_layout.addWidget(max_image_preview_zoom_spin_box, 6, 1,
                                Qt.AlignmentFlag.AlignLeft)

        # Multi-image preview: the variant grid and its overlay.
        preview_layout = add_section('Multi-Image Preview')
        preview_layout.addWidget(
            QLabel('Group tags & show grid when multiple images are selected'),
            0, 0, Qt.AlignmentFlag.AlignRight)
        preview_layout.addWidget(variant_grid_view_check_box, 0, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        preview_layout.addWidget(
            QLabel('Max grid cells for multi-image preview'), 1, 0,
            Qt.AlignmentFlag.AlignRight)
        preview_layout.addWidget(variant_grid_cell_cap_spin_box, 1, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        preview_layout.addWidget(QLabel('Show grid page/count overlay'),
                                 2, 0, Qt.AlignmentFlag.AlignRight)
        preview_layout.addWidget(show_grid_overlay_check_box, 2, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        preview_layout.addWidget(grid_overlay_font_size_label, 3, 0,
                                 Qt.AlignmentFlag.AlignRight)
        preview_layout.addWidget(grid_overlay_font_size_spin_box, 3, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        preview_layout.addWidget(grid_overlay_transparency_label, 4, 0,
                                 Qt.AlignmentFlag.AlignRight)
        preview_layout.addWidget(grid_overlay_transparency_spin_box, 4, 1,
                                 Qt.AlignmentFlag.AlignLeft)

        # Tags: the separator and the tag editing behavior.
        tags_layout = add_section('Tags')
        tags_layout.addWidget(QLabel('Tag separator (\\n for newline)'),
                              0, 0, Qt.AlignmentFlag.AlignRight)
        tags_layout.addWidget(tag_separator_line_edit, 0, 1,
                              Qt.AlignmentFlag.AlignLeft)
        tags_layout.addWidget(QLabel('Insert space after tag separator'),
                              1, 0, Qt.AlignmentFlag.AlignRight)
        tags_layout.addWidget(self.insert_space_after_tag_separator_check_box,
                              1, 1, Qt.AlignmentFlag.AlignLeft)
        tags_layout.addWidget(QLabel('Show tag autocomplete suggestions'),
                              2, 0, Qt.AlignmentFlag.AlignRight)
        tags_layout.addWidget(autocomplete_tags_check_box, 2, 1,
                              Qt.AlignmentFlag.AlignLeft)

        # Auto-captioning: the models and the llama-server backend.
        captioning_layout = add_section('Auto-Captioning')
        captioning_layout.addWidget(
            QLabel('Auto-captioning models directory'), 0, 0,
            Qt.AlignmentFlag.AlignRight)
        captioning_layout.addWidget(self.models_directory_line_edit, 0, 1,
                                    Qt.AlignmentFlag.AlignLeft)
        captioning_layout.addWidget(models_directory_button, 1, 1,
                                    Qt.AlignmentFlag.AlignLeft)
        captioning_layout.addWidget(QLabel('llama-server binary path'),
                                    2, 0, Qt.AlignmentFlag.AlignRight)
        captioning_layout.addWidget(self.llama_server_path_line_edit,
                                    2, 1, Qt.AlignmentFlag.AlignLeft)

        # Storage: where the tags and descriptions live.
        storage_layout = add_section('Storage')
        storage_layout.addWidget(QLabel('Tags and descriptions storage'),
                                 0, 0, Qt.AlignmentFlag.AlignRight)
        storage_layout.addWidget(self.storage_backend_combo, 0, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        storage_layout.addWidget(QLabel('Database location'), 1, 0,
                                 Qt.AlignmentFlag.AlignRight)
        storage_layout.addWidget(self.database_location_line_edit, 1, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        location_buttons = QHBoxLayout()
        location_buttons.setSpacing(8)
        location_buttons.addWidget(self.database_location_button)
        location_buttons.addWidget(self.database_default_button)
        # Deliberately no addStretch() here: a stretch item inside a nested
        # layout makes QGridLayout give the whole extra width to column 1
        # (column 0 stays at its minimum), so the labels and values stop
        # lining up with the other sections when the dialog is widened.
        # Without it the buttons stay left-aligned in the column anyway,
        # and the grid distributes the extra width like every other section.
        storage_layout.addLayout(location_buttons, 2, 1,
                                 Qt.AlignmentFlag.AlignLeft)
        storage_layout.addWidget(clear_database_button, 3, 1,
                                 Qt.AlignmentFlag.AlignLeft)

        # Thumbnail cache: derived data, regenerated as needed.
        cache_layout = add_section('Thumbnail Cache')
        cache_layout.addWidget(QLabel('Thumbnail cache max size (MB)'),
                                0, 0, Qt.AlignmentFlag.AlignRight)
        cache_layout.addWidget(thumbnail_cache_max_size_spin_box, 0, 1,
                                Qt.AlignmentFlag.AlignLeft)
        cache_layout.addWidget(clear_thumbnail_cache_button, 1, 1,
                                Qt.AlignmentFlag.AlignLeft)

        # Give every section the same column minimums so the labels' right
        # edges — and the values' left edges — line up across sections, like
        # the single shared columns of the old single-grid layout: column 0
        # the widest label plus a little breathing room, column 1 the widest
        # value's minimum. Column 1 is forced to that common minimum on every
        # section rather than left to each section's own contents: at the
        # default width the grid is exactly as wide as the widest section needs
        # (the 400px line edits), so a section of narrow values would spend its
        # spare width growing column 0 past the wide-value sections'.
        label_width = 0
        value_width = 0
        for section in self.sections:
            grid = section.grid_layout
            for row in range(grid.rowCount()):
                item = grid.itemAtPosition(row, 0)
                if item is not None and item.widget() is not None:
                    label_width = max(label_width,
                                      item.widget().sizeHint().width())
                value_item = grid.itemAtPosition(row, 1)
                if value_item is not None:
                    value_width = max(value_width,
                                      value_item.minimumSize().width())
        for section in self.sections:
            section.grid_layout.setColumnMinimumWidth(0, label_width + 12)
            section.grid_layout.setColumnMinimumWidth(1, value_width)

        # Keep the sections at the top when the viewport is taller than
        # their content (the warning label hidden).
        content_layout.addStretch()

        # The restart warning sits below the scroll area so it stays visible
        # at any scroll position.
        self.restart_warning = ('Restart the application to apply the new '
                                'settings.')
        self.warning_label = QLabel(self.restart_warning)
        self.warning_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.warning_label.setContentsMargins(12, 6, 12, 10)
        self.warning_label.setStyleSheet('color: red;')
        layout.addWidget(self.warning_label)
        # Compute the size from the content widget: the scroll area's own
        # size hint does not reflect the content's size (it reports the
        # viewport size), so the dimensions come from the content's minimum
        # size — the sections never shrink below it — plus room for the
        # vertical scrollbar when it appears, and the warning label's
        # height (so showing the warning does not make the scrollbar
        # appear). Both dimensions stay resizable within safe bounds: the
        # width down to `width` (shrinking below it would clip the rows,
        # the horizontal scrollbar is off) and the height down to one
        # section card plus the warning, so edge-dragging and maximizing
        # agree on what the window can do; widening only adds empty space
        # beside the values. The height starts capped to the available
        # screen height, so the dialog fits a smaller monitor by default.
        width = (content_widget.minimumSizeHint().width()
                 + QApplication.style().pixelMetric(
                     QStyle.PixelMetric.PM_ScrollBarExtent))
        height = (content_widget.minimumSizeHint().height()
                  + self.warning_label.sizeHint().height())
        screen = QApplication.primaryScreen()
        if screen is not None:
            height = min(height, screen.availableGeometry().height() - 40)
        self.setMinimumWidth(width)
        self.setMinimumHeight(
            self.warning_label.sizeHint().height()
            + min(section.minimumSizeHint().height()
                  for section in self.sections))
        self.resize(width, height)
        self.warning_label.hide()

    @Slot()
    def show_restart_warning(self):
        self.warning_label.setText(self.restart_warning)
        self.warning_label.show()

    def disable_insert_space_after_tag_separator_check_box(self):
        # Only disabled, not unchecked: the setting still applies to a '\n'
        # separator (`get_tag_separator` appends the space to any
        # separator), and a programmatic `setChecked` would persist the
        # change — merely opening the dialog with a '\n' separator must not
        # rewrite the user's stored setting.
        self.insert_space_after_tag_separator_check_box.setEnabled(False)

    @Slot(str)
    def handle_tag_separator_change(self, tag_separator: str):
        if not tag_separator:
            self.warning_label.setText('The tag separator cannot be empty.')
            self.warning_label.show()
            return
        if tag_separator == r'\n':
            tag_separator = '\n'
            self.disable_insert_space_after_tag_separator_check_box()
        else:
            self.insert_space_after_tag_separator_check_box.setEnabled(True)
        self.settings.setValue('tag_separator', tag_separator)
        self.show_restart_warning()

    @Slot()
    def set_models_directory_path(self):
        models_directory_path = self.settings.value(
            'models_directory_path',
            defaultValue=DEFAULT_SETTINGS['models_directory_path'], type=str)
        if models_directory_path:
            initial_directory_path = models_directory_path
        elif self.settings.contains('directory_path'):
            initial_directory_path = self.settings.value('directory_path')
        else:
            initial_directory_path = ''
        models_directory_path = QFileDialog.getExistingDirectory(
            parent=self, caption='Select directory containing auto-captioning '
                                 'models',
            dir=initial_directory_path)
        if models_directory_path:
            self.models_directory_line_edit.setText(models_directory_path)

    def _update_storage_rows_enabled(self):
        """
        Enable the database location row only while SQLite storage is
        selected.
        """
        is_sqlite = self.storage_backend_combo.currentData() == 'sqlite'
        self.database_location_line_edit.setEnabled(is_sqlite)
        self.database_location_button.setEnabled(is_sqlite)
        self.database_default_button.setEnabled(is_sqlite)

    @Slot(int)
    def handle_storage_backend_change(self, index: int):
        self._update_storage_rows_enabled()
        self.storage_backend_change_requested.emit(
            self.storage_backend_combo.currentData())

    def revert_storage_backend(self, value: str):
        """
        Restore the storage backend combo to `value` without re-emitting
        the change signal (used when a switch is canceled or fails).
        """
        index = self.storage_backend_combo.findData(value)
        if index == -1:
            return
        self.storage_backend_combo.blockSignals(True)
        self.storage_backend_combo.setCurrentIndex(index)
        self.storage_backend_combo.blockSignals(False)
        self._update_storage_rows_enabled()

    def _effective_database_location(self) -> Path:
        """
        The database location the line edit currently represents (the text,
        or the platform default when it is empty).
        """
        text = self.database_location_line_edit.text().strip()
        if text:
            return Path(text)
        return get_default_database_path()

    @Slot()
    def set_database_location_path(self):
        """
        Choose a database location with a file dialog. The save dialog is
        asked not to confirm overwriting an existing file so that selecting a
        location that already has a database simply returns the path; the
        "use the existing database / overwrite it with the current one"
        choice is then handled by `handle_database_location_commit`, exactly
        like the typed location and the Default button.
        """
        database_location = self.settings.value(
            'database_path',
            defaultValue=DEFAULT_SETTINGS['database_path'], type=str)
        initial_path = (Path(database_location).parent
                        if database_location
                        else get_default_database_path().parent)
        database_location = QFileDialog.getSaveFileName(
            parent=self, caption='Select location of the TagGUI database',
            dir=str(initial_path),
            filter='SQLite database (*.sqlite3)',
            options=QFileDialog.Option.DontConfirmOverwrite)[0]
        if database_location:
            self.database_location_line_edit.setText(database_location)
            self.handle_database_location_commit()

    @Slot()
    def reset_database_location_to_default(self):
        """
        Restore the platform-default database location. The same rules as a
        typed location apply: a database at the current location is moved to
        the default location, or — if a database already exists there and the
        user declines to overwrite it — that existing one is used.
        """
        self.database_location_line_edit.setText(
            str(get_default_database_path()))
        self.handle_database_location_commit()

    @Slot()
    def handle_database_location_commit(self):
        """
        Persist the committed database location. When it has changed and a
        database exists at the old location, move it to the new location.
        When a database already exists at the new location, ask whether to
        overwrite it; if the user declines, the existing database at the new
        location is used instead (the old one is left in place). After the
        active database has changed (moved, adopted, or newly selected), emit
        `database_changed_requested` so the main window re-points its storage
        and reloads the directory.
        """
        new_location = self._effective_database_location()
        old_location = self._last_database_location
        if new_location == old_location:
            return
        self._last_database_location = new_location
        # Store the platform default as an empty string (so the setting reads
        # as "default"); otherwise store the explicit path.
        self.settings.setValue(
            'database_path',
            '' if new_location == get_default_database_path()
            else str(new_location))
        if old_location.is_file():
            try:
                if new_location.is_file():
                    message_box = QMessageBox()
                    message_box.setWindowTitle('Move Database')
                    message_box.setIcon(QMessageBox.Icon.Warning)
                    message_box.setText(f'A database already exists at '
                                        f'{new_location}.')
                    message_box.setInformativeText(
                        f'Overwrite it with the database at {old_location}? '
                        'If you decline, the existing database at the new '
                        'location is used instead.')
                    message_box.setStandardButtons(
                        QMessageBox.StandardButton.Yes
                        | QMessageBox.StandardButton.No)
                    # Overwriting is destructive, so the safe button (No) is
                    # the default.
                    message_box.setDefaultButton(
                        QMessageBox.StandardButton.No)
                    if message_box.exec() != QMessageBox.StandardButton.Yes:
                        # Use the existing database at the new location. It
                        # is already the active one (adopted and persisted
                        # above), and the database at the old location is
                        # left in place.
                        QMessageBox.information(
                            self, 'Move Database',
                            f'Using the existing database at '
                            f'{new_location}.')
                        self.database_changed_requested.emit()
                        return
                migrate_database(old_location, new_location)
            except OSError:
                # The move failed; the database at the old location is
                # intact, so restore it.
                self._revert_database_location(old_location)
                QMessageBox.critical(self, 'Error',
                                     f'Failed to move the database to '
                                     f'{new_location}.')
                return
            QMessageBox.information(self, 'Move Database',
                                    f'The database has been moved to '
                                    f'{new_location}.')
        # The active database is now `new_location`: the old one was moved
        # there, an existing one was adopted, or it was newly selected with
        # nothing to move. Re-point the live storage to it and reload the
        # directory so the in-memory tags and descriptions come from it
        # rather than from the database that was in use before.
        self.database_changed_requested.emit()

    def _revert_database_location(self, previous_location: Path):
        """
        Restore the database location line edit and setting to
        `previous_location`.
        """
        default_location = get_default_database_path()
        self.settings.setValue(
            'database_path',
            '' if previous_location == default_location
            else str(previous_location))
        self.database_location_line_edit.setText(str(previous_location))
        self._last_database_location = previous_location

    @Slot()
    def handle_clear_database(self):
        """
        Delete all records from the database (the database file itself stays
        usable, and nothing outside it is touched).
        """
        database_path = get_database_path()
        if not database_path.is_file():
            QMessageBox.information(self, 'Clear Database',
                                    f'There is no database at '
                                    f'{database_path}.')
            return
        message_box = QMessageBox()
        message_box.setWindowTitle('Clear Database')
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setText(
            f'Permanently delete all tags and descriptions stored in the '
            f'TagGUI database at {database_path}?')
        message_box.setInformativeText(
            'This cannot be undone. Image files and .txt caption files are '
            'not affected.')
        message_box.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        # A destructive action, so the safe button is the default.
        message_box.setDefaultButton(QMessageBox.StandardButton.No)
        if message_box.exec() != QMessageBox.StandardButton.Yes:
            return
        try:
            cleared_count = clear_database(database_path)
        except sqlite3.Error:
            QMessageBox.critical(self, 'Error',
                                 f'Failed to clear the database at '
                                 f'{database_path}.')
            return
        QMessageBox.information(
            self, 'Clear Database',
            f'Cleared {cleared_count} '
            f'{pluralize("image record", cleared_count)} from the database.')
        # The database is now empty, but the loaded images still show their
        # (now deleted) tags and descriptions. Ask the main window to reload
        # the directory so they are cleared from the display too.
        self.database_changed_requested.emit()

    @Slot()
    def handle_clear_thumbnail_cache(self):
        """
        Delete all cached thumbnails. The cache is derived data — every
        entry is regenerated from its image when next shown — so only the
        cache files are touched, and the running image list keeps the
        thumbnails it has already displayed.
        """
        # `has_cache_files`, not the total size: the size sweep stats every
        # cache file on the GUI thread (tens of ms on a large cache), and
        # the confirmation only needs to know whether there is anything.
        if not has_cache_files():
            QMessageBox.information(
                self, 'Clear Thumbnail Cache', 'The thumbnail cache is empty.')
            return
        reply = get_confirmation_dialog_reply(
            'Clear Thumbnail Cache',
            'Delete all cached thumbnails? They will be regenerated as '
            'needed the next time their images are shown.')
        if reply == QMessageBox.StandardButton.Yes:
            cleared_count = clear_cache()
            QMessageBox.information(
                self, 'Clear Thumbnail Cache',
                f'Deleted {cleared_count} '
                f'{pluralize("thumbnail", cleared_count)} from the cache.')
