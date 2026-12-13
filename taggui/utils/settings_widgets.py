from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QComboBox, QDoubleSpinBox, QLineEdit,
                               QPlainTextEdit, QSizePolicy, QSlider,
                               QSpinBox)

from utils.big_widgets import BigCheckBox
from utils.focused_scroll_mixin import FocusedScrollMixin
from utils.settings import get_settings


class SettingsBigCheckBox(BigCheckBox):
    def __init__(self, key: str, default: bool, text: str | None = None):
        super().__init__(text)
        settings = get_settings()
        self.setChecked(settings.value(key, default, type=bool))
        self.stateChanged.connect(
            lambda state: settings.setValue(
                key, state == Qt.CheckState.Checked.value))


class SettingsComboBox(QComboBox):
    def __init__(self, key: str, default: str | None = None):
        super().__init__()
        self.key = key
        self.default = default
        self.settings = get_settings()
        # The combo box must be able to shrink to almost nothing (the
        # drop-down arrow) so that a narrow dock, like the Auto-Captioner
        # sidebar, can fit the settings form. With the default
        # `AdjustToContentsOnFirstShow` size-adjust policy the *minimum*
        # width is the current text's width once shown — and the model ids
        # are long (local model paths are longer) — which would push the
        # drop-down button out of the visible area instead of shrinking the
        # combo box. Zeroing the minimum contents length makes the size
        # hints independent of the text, and the `Expanding` policy then
        # fills whatever width the layout has left.
        self.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Fixed)

    def addItems(self, texts: list[str]):
        setting: str = self.settings.value(self.key, self.default, type=str)
        super().addItems(texts)
        self.currentTextChanged.connect(
            lambda text: self.settings.setValue(self.key, text))
        if setting:
            self.setCurrentText(setting)


class FocusedScrollSettingsComboBox(FocusedScrollMixin, SettingsComboBox):
    pass


class FocusedScrollSettingsDoubleSpinBox(FocusedScrollMixin, QDoubleSpinBox):
    def __init__(self, key: str, default: float, minimum: float,
                 maximum: float):
        super().__init__()
        # The range must be set here so that the setting value is not clamped
        # by the default range.
        self.setRange(minimum, maximum)
        settings = get_settings()
        self.setValue(settings.value(key, default, type=float))
        self.valueChanged.connect(lambda value: settings.setValue(key, value))


class SettingsSpinBox(QSpinBox):
    def __init__(self, key: str, default: int, minimum: int, maximum: int):
        super().__init__()
        self.key = key
        self.setRange(minimum, maximum)
        settings = get_settings()
        self.setValue(settings.value(key, default, type=int))
        self.valueChanged.connect(lambda value: settings.setValue(key, value))


class FocusedScrollSettingsSpinBox(FocusedScrollMixin, SettingsSpinBox):
    pass


class SettingsSlider(QSlider):
    def __init__(self, key: str, default: int, minimum: int, maximum: int):
        super().__init__(Qt.Orientation.Horizontal)
        # The range must be set here so that a stored value outside it
        # (for example from a wider legacy range) is safely clamped.
        self.setRange(minimum, maximum)
        settings = get_settings()
        self.setValue(int(settings.value(key, default, type=int)))
        self.valueChanged.connect(lambda value: settings.setValue(key, value))


class FocusedScrollSettingsSlider(FocusedScrollMixin, SettingsSlider):
    pass


class SettingsLineEdit(QLineEdit):
    def __init__(self, key: str, default: str = ''):
        super().__init__()
        settings = get_settings()
        self.setText(settings.value(key, default, type=str))
        self.textChanged.connect(lambda text: settings.setValue(key, text))


class SettingsPlainTextEdit(QPlainTextEdit):
    def __init__(self, key: str, default: str = ''):
        super().__init__()
        settings = get_settings()
        self.setPlainText(settings.value(key, default, type=str))
        self.textChanged.connect(lambda: settings.setValue(key,
                                                           self.toPlainText()))
