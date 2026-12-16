from pathlib import Path

from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog,
                                QGridLayout, QHBoxLayout, QLabel, QMessageBox,
                                QPushButton, QVBoxLayout)

from models.image_export import (ExportMode, ExportResult, export_images,
                                  is_in_place, plan_export_names)
from models.image_list_model import ImageListModel, Scope
from utils.settings_widgets import (SettingsBigCheckBox, SettingsComboBox,
                                     SettingsLineEdit)
from utils.utils import pluralize
from widgets.image_list import trash_images

# How many files are listed in the override and summary dialogs before the
# list is truncated.
MAX_LISTED_FILES = 20


class ExportImagesDialog(QDialog):
    def __init__(self, parent, image_list_model: ImageListModel,
                 reload_callback=None):
        super().__init__(parent)
        self.image_list_model = image_list_model
        # Called after a move export deleted originals, so the main image
        # list drops the files that left its folder.
        self.reload_callback = reload_callback
        self.setWindowTitle('Export Images')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)
        description_label = QLabel(
            'Export the images in the chosen scope to the output folder. '
            'Images with the same file name are renamed (cat.jpg, cat_1.jpg, '
            '...) so that nothing is overwritten by the export itself.')
        description_label.setWordWrap(True)
        layout.addWidget(description_label)
        grid_layout = QGridLayout()
        grid_layout.addWidget(QLabel('Scope'), 0, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Image files'), 1, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Output folder'), 3, 0,
                              Qt.AlignmentFlag.AlignRight)
        self.scope_combo_box = SettingsComboBox(
            key='export_scope', default=Scope.FILTERED_IMAGES.value)
        self.scope_combo_box.addItems(list(Scope))
        self.scope_combo_box.currentTextChanged.connect(
            self.update_export_button)
        grid_layout.addWidget(self.scope_combo_box, 0, 1)
        self.image_mode_combo_box = SettingsComboBox(
            key='export_image_mode', default=ExportMode.COPY.value)
        self.image_mode_combo_box.addItems(list(ExportMode))
        grid_layout.addWidget(self.image_mode_combo_box, 1, 1)
        self.move_images_check_box = SettingsBigCheckBox(
            key='export_move_images', default=False, text='Move images')
        self.move_images_check_box.setToolTip(
            'After the export, delete each exported image from its current '
            'folder (to the Recycle Bin), so that only the copy in the '
            'output folder remains. In Symlink mode a regular file is '
            'exported as a real copy instead of a link — a link cannot own '
            'the data and would dangle once the original is gone.')
        grid_layout.addWidget(self.move_images_check_box, 2, 1)
        self.output_folder_line_edit = SettingsLineEdit(
            key='export_directory')
        # The field must be wide enough to show a remembered output folder
        # path instead of truncating it to a few characters; without a
        # minimum the dialog opens at its (tiny) size hint — a scrunched
        # window where the path field is barely a hundred pixels wide. The
        # Settings dialog's path fields use the same 400 px minimum.
        self.output_folder_line_edit.setMinimumWidth(400)
        self.browse_button = QPushButton('Browse...')
        # Browse must never grab Enter: the default action of the dialog is
        # to export, so the default button is `export_button`, not Browse.
        self.browse_button.setAutoDefault(False)
        self.browse_button.clicked.connect(self.browse_output_folder)
        folder_layout = QHBoxLayout()
        folder_layout.addWidget(self.output_folder_line_edit)
        folder_layout.addWidget(self.browse_button)
        grid_layout.addLayout(folder_layout, 3, 1)
        self.write_text_files_check_box = SettingsBigCheckBox(
            key='export_write_text_files', default=True,
            text='Write tags to text files')
        grid_layout.addWidget(self.write_text_files_check_box, 4, 1)
        layout.addLayout(grid_layout)
        self.export_button = QPushButton('Export')
        self.export_button.clicked.connect(self.export)
        layout.addWidget(self.export_button)
        # Export is the dialog's default button — set now that it is parented
        # to the dialog, so the dialog registers it: pressing Enter exports
        # instead of opening the folder picker, which the first auto-default
        # button, Browse, would otherwise claim.
        self.export_button.setDefault(True)
        self.update_export_button()

    def showEvent(self, event):
        super().showEvent(event)
        # The Export button is the dialog's default control: focus it on open
        # so that Enter (or a click) exports immediately.
        self.export_button.setFocus()

    def get_scope(self) -> Scope:
        """
        Get the selected scope. The saved value may be missing or no
        longer valid, so fall back to filtered images in that case.
        """
        try:
            return Scope(self.scope_combo_box.currentText())
        except ValueError:
            return Scope.FILTERED_IMAGES

    def get_image_mode(self) -> ExportMode:
        """
        Get the selected image file mode. The saved value may be missing or
        no longer valid, so fall back to copy in that case.
        """
        try:
            return ExportMode(self.image_mode_combo_box.currentText())
        except ValueError:
            return ExportMode.COPY

    @Slot()
    def update_export_button(self):
        image_count = len(self.image_list_model.get_images_in_scope(
            self.get_scope()))
        self.export_button.setText(f'Export {image_count} '
                                    f'{pluralize("image", image_count)}')

    @Slot()
    def browse_output_folder(self):
        output_folder = QFileDialog.getExistingDirectory(
            parent=self, caption='Select the output folder',
            dir=self.output_folder_line_edit.text())
        if output_folder:
            self.output_folder_line_edit.setText(output_folder)

    def confirm_export(self, output_folder: Path, overrides: list[str],
                       move_count: int) -> bool:
        """
        Warn the user about the overwriting and the destructive parts of the
        export, and ask whether to proceed. `overrides` are the files in the
        output folder that would be overwritten; `move_count` is how many
        original image files (and their caption files, when there are any)
        would be moved to the Recycle Bin — 0 when "Move images" is off.
        """
        parts = []
        if overrides:
            message = (f'The following files already exist in '
                       f'{output_folder} and will be overwritten:')
            for name in overrides[:MAX_LISTED_FILES]:
                message += f'\n  {name}'
            if len(overrides) > MAX_LISTED_FILES:
                message += (f'\n  ... and '
                            f'{len(overrides) - MAX_LISTED_FILES} more')
            parts.append(message)
        if move_count:
            singular = move_count == 1
            parts.append(
                f'The {move_count} {pluralize("image", move_count)} will be '
                f'moved: after the export, '
                f'{"its" if singular else "their"} original image '
                f'{"file is" if singular else "files are"} deleted (put in '
                f'the Recycle Bin), so that only the copy in the output '
                f'folder remains.')
        if not parts:
            return True
        message_box = QMessageBox()
        message_box.setWindowTitle('Export Images')
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setText('\n\n'.join(parts))
        message_box.setStandardButtons(
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No)
        message_box.setDefaultButton(QMessageBox.StandardButton.Yes)
        return message_box.exec() == QMessageBox.StandardButton.Yes

    def show_export_summary(self, result: ExportResult,
                            moved_count: int = 0):
        image_count = len(result.exported_images)
        message = (f'Exported {image_count} {pluralize("image", image_count)} '
                   f'to {self.output_folder_line_edit.text()}.')
        if moved_count:
            message += (f' Moved {moved_count} '
                        f'{pluralize("original image", moved_count)} to the '
                        f'Recycle Bin.')
        if self.write_text_files_check_box.isChecked():
            text_file_count = len(result.written_text_files)
            message += (f' Wrote {text_file_count} '
                        f'{pluralize("text file", text_file_count)}.')
            if result.skipped_text_files:
                skipped = result.skipped_text_files
                message += (f' {skipped} {pluralize("image", skipped)} had no '
                            f'tags or description, so no text file was '
                            f'written for {"it" if skipped == 1 else "them"}.')
        if result.failed:
            message += '\n\nThe following images failed to export:'
            for image, error in result.failed[:MAX_LISTED_FILES]:
                message += f'\n  {image.path}: {error}'
            if len(result.failed) > MAX_LISTED_FILES:
                message += (f'\n  ... and '
                            f'{len(result.failed) - MAX_LISTED_FILES} more')
        message_box = QMessageBox()
        message_box.setWindowTitle('Export Images')
        message_box.setIcon(QMessageBox.Icon.Critical if result.failed
                             else QMessageBox.Icon.Information)
        message_box.setText(message)
        message_box.exec()

    @Slot()
    def export(self):
        output_folder_text = self.output_folder_line_edit.text().strip()
        if not output_folder_text:
            QMessageBox.warning(
                self, 'Export Images', 'Please choose an output folder.')
            return
        output_folder = Path(output_folder_text)
        scope = self.get_scope()
        images = self.image_list_model.get_images_in_scope(scope)
        if not images:
            scope_text = {
                Scope.ALL_IMAGES: 'images in the full dataset',
                Scope.FILTERED_IMAGES: 'images in the current view',
                Scope.SELECTED_IMAGES: 'selected images',
            }[scope]
            QMessageBox.information(
                self, 'Export Images',
                f'There are no {scope_text} to export.')
            return
        write_text_files = self.write_text_files_check_box.isChecked()
        move_images = self.move_images_check_box.isChecked()
        try:
            planned, overrides = plan_export_names(
                images, output_folder, write_text_files)
        except OSError as error:
            # `plan_export_names` lists the output folder first; a folder
            # that cannot be listed (e.g. unreadable) would otherwise
            # escape the slot with a traceback and no message to the user.
            QMessageBox.critical(
                self, 'Export Images',
                f'Could not list the files in {output_folder}: {error}')
            return
        # How many originals the move will remove: every planned image whose
        # destination is not its own file (an image already in the output
        # folder — even reached through a symlinked folder alias — is
        # exported in place and never removed).
        move_count = 0
        if move_images:
            move_count = sum(
                1 for image, destination_path in planned
                if not is_in_place(image.path, destination_path))
        if (overrides or move_count) and not self.confirm_export(
                output_folder, overrides, move_count):
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = export_images(images, self.image_list_model.tag_separator,
                                   output_folder, self.get_image_mode(),
                                   write_text_files, move=move_images)
        except OSError as exception:
            QMessageBox.critical(self, 'Export Images', str(exception))
            return
        finally:
            QApplication.restoreOverrideCursor()
        # A move export removes the originals (recoverably, via the Recycle
        # Bin) only after their destination was created or replaced: the
        # model reports exactly those sources (only successfully exported
        # images; an image exported in place is never listed — it is the
        # only copy).
        moved_count = 0
        if move_images and result.movable_sources:
            moved = trash_images(
                self, result.movable_sources,
                [image.path for image in self.image_list_model.images])
            moved_count = len(moved)
            if moved_count and callable(self.reload_callback):
                self.reload_callback()
        # A successful export shows no popup: success is implied unless an
        # image failed to export. Only report the result when something
        # failed, so a clean export (move or copy) closes straight away.
        if result.failed:
            self.show_export_summary(result, moved_count)
        self.accept()
