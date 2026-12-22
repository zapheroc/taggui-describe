from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import (QApplication, QDialog, QGridLayout, QLabel,
                               QMessageBox, QPushButton, QVBoxLayout)

from models.image_export import (CaptionContent, TextFileExportResult,
                                 plan_text_file_writes, write_text_files)
from models.image_list_model import ImageListModel, Scope
from utils.settings_widgets import SettingsComboBox
from utils.utils import pluralize

# How many files the overwrite confirmation and the failure summary list
# before the list is truncated (the Export Images dialog's convention).
MAX_LISTED_FILES = 20


class WriteTextFilesDialog(QDialog):
    """
    Writes a `<name>.txt` caption file next to each image in the chosen
    scope (the layout image-model training expects), holding its tags, its
    description, or both. The app's own tags and descriptions are not
    changed — the files are written for use outside the app.

    The tool is only offered in database storage mode: there the `.txt`
    files next to the images are not the app's storage, and writing them
    is safe. In text-file mode they ARE the app's storage, so the main
    window disables this action (see
    `MainWindow._update_write_text_files_action`).
    """

    def __init__(self, parent, image_list_model: ImageListModel):
        super().__init__(parent)
        self.image_list_model = image_list_model
        self.setWindowTitle('Write Text Files')
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(20)
        description_label = QLabel(
            'Write a text file for each image in the chosen scope, next to '
            'the image itself (its file name with a .txt extension), '
            'holding its tags, its description, or both — the layout image '
            'model training expects. The files are written for use outside '
            'this app; the app\'s own tags and descriptions are not '
            'changed.')
        description_label.setWordWrap(True)
        layout.addWidget(description_label)
        grid_layout = QGridLayout()
        grid_layout.addWidget(QLabel('Scope'), 0, 0,
                              Qt.AlignmentFlag.AlignRight)
        grid_layout.addWidget(QLabel('Content'), 1, 0,
                              Qt.AlignmentFlag.AlignRight)
        self.scope_combo_box = SettingsComboBox(
            key='text_export_scope', default=Scope.FILTERED_IMAGES.value)
        self.scope_combo_box.addItems(list(Scope))
        self.scope_combo_box.currentTextChanged.connect(
            self.update_export_button)
        grid_layout.addWidget(self.scope_combo_box, 0, 1)
        self.content_combo_box = SettingsComboBox(
            key='text_export_content',
            default=CaptionContent.TAGS_AND_DESCRIPTION.value)
        self.content_combo_box.addItems(list(CaptionContent))
        grid_layout.addWidget(self.content_combo_box, 1, 1)
        layout.addLayout(grid_layout)
        self.export_button = QPushButton('Export')
        self.export_button.clicked.connect(self.export)
        layout.addWidget(self.export_button)
        # Export is the dialog's only button and its default: pressing
        # Enter exports.
        self.export_button.setDefault(True)
        self.update_export_button()

    def showEvent(self, event):
        super().showEvent(event)
        # The Export button is the dialog's default control: focus it on
        # open so that Enter exports immediately.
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

    def get_content(self) -> CaptionContent:
        """
        Get the selected content choice. The saved value may be missing or
        no longer valid, so fall back to both in that case.
        """
        try:
            return CaptionContent(self.content_combo_box.currentText())
        except ValueError:
            return CaptionContent.TAGS_AND_DESCRIPTION

    @Slot()
    def update_export_button(self):
        image_count = len(self.image_list_model.get_images_in_scope(
            self.get_scope()))
        self.export_button.setText(f'Export {image_count} '
                                    f'{pluralize("image", image_count)}')

    def confirm_overwrite(self, existing: list[str]) -> bool:
        """
        Warn the user about the text files that will be overwritten, and
        ask whether to proceed. `existing` are the paths of the files that
        already exist at the planned targets.
        """
        message = ('The following text files already exist and will be '
                   'overwritten:')
        for path in existing[:MAX_LISTED_FILES]:
            message += f'\n  {path}'
        if len(existing) > MAX_LISTED_FILES:
            message += (f'\n  ... and '
                        f'{len(existing) - MAX_LISTED_FILES} more')
        message_box = QMessageBox()
        message_box.setWindowTitle('Write Text Files')
        message_box.setIcon(QMessageBox.Icon.Warning)
        message_box.setText(message)
        message_box.setStandardButtons(
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No)
        message_box.setDefaultButton(QMessageBox.StandardButton.Yes)
        return message_box.exec() == QMessageBox.StandardButton.Yes

    @staticmethod
    def _empty_content_text(content: CaptionContent) -> str:
        """What the skipped images 'had no' of, for the summary's skip note."""
        if content == CaptionContent.TAGS_ONLY:
            return 'tags'
        if content == CaptionContent.DESCRIPTION_ONLY:
            return 'a description'
        return 'tags or a description'

    def show_export_summary(self, result: TextFileExportResult,
                            skipped_count: int,
                            content: CaptionContent):
        written_count = len(result.written)
        message = (f'Wrote {written_count} '
                   f'{pluralize("text file", written_count)} next to the '
                   f'images.')
        if skipped_count:
            message += (f' {skipped_count} '
                        f'{pluralize("image", skipped_count)} had no '
                        f'{self._empty_content_text(content)}, so no text '
                        f'file was written for '
                        f'{"it" if skipped_count == 1 else "them"}.')
        if result.failed:
            message += '\n\nThe following images failed to write:'
            for image, error in result.failed[:MAX_LISTED_FILES]:
                message += f'\n  {image.path}: {error}'
            if len(result.failed) > MAX_LISTED_FILES:
                message += (f'\n  ... and '
                            f'{len(result.failed) - MAX_LISTED_FILES} more')
        message_box = QMessageBox()
        message_box.setWindowTitle('Write Text Files')
        message_box.setIcon(QMessageBox.Icon.Critical if result.failed
                             else QMessageBox.Icon.Information)
        message_box.setText(message)
        message_box.exec()

    @Slot()
    def export(self):
        scope = self.get_scope()
        images = self.image_list_model.get_images_in_scope(scope)
        if not images:
            scope_text = {
                Scope.ALL_IMAGES: 'images in the full dataset',
                Scope.FILTERED_IMAGES: 'images in the current view',
                Scope.SELECTED_IMAGES: 'selected images',
            }[scope]
            QMessageBox.information(
                self, 'Write Text Files',
                f'There are no {scope_text} to export.')
            return
        content = self.get_content()
        planned, existing = plan_text_file_writes(
            images, content, self.image_list_model.tag_separator)
        if existing and not self.confirm_overwrite(existing):
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = write_text_files(planned)
        finally:
            QApplication.restoreOverrideCursor()
        # A successful export shows no popup: success is implied unless an
        # image failed to write. An export that wrote nothing at all (every
        # image was skipped for its empty content) is also reported, so the
        # user is not left wondering whether anything happened.
        if result.failed or not result.written:
            self.show_export_summary(result, len(images) - len(planned),
                                     content)
        self.accept()