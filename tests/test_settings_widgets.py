"""
`utils/settings_widgets.py`: the `SettingsComboBox` sizing contract.

The Auto-Captioner sidebar is a narrow dock: its settings form must be able
to shrink to fit it. A combo box left on the default
`AdjustToContentsOnFirstShow` size-adjust policy pins its *minimum* width to
the model text's width once shown — the model ids are long, and a local
model directory path is longer — which kept the model combo box at its
text's width and pushed its drop-down button out of the visible area when
the dock was narrowed, instead of the combo box shrinking. `SettingsComboBox`
therefore uses `AdjustToMinimumContentsLengthWithIcon` with a zero minimum
contents length and an `Expanding` size policy, so the combo box shrinks to
the drop-down arrow's width and grows to fill the available width.
"""
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (QComboBox, QLabel, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)

from auto_captioning import models_list
from utils.settings_widgets import SettingsComboBox
from widgets.auto_captioner import AutoCaptioner, CaptionSettingsForm

# A long local model directory path — the longest realistic model id (the
# Hugging Face repo ids are shorter, a custom local model path is not).
LONG_MODEL_ID = '/tmp/models/a/very/long/nested/path/to/my-custom-model'


@pytest.fixture
def normalized_font(qapp):
    """Pin the app font for pixel-stable geometry assertions.

    The `main_window` fixture (conftest) sets the global app font to the
    default `font_size` (16 pt) via `MainWindow.set_font_size` and never
    restores it, so a test that runs after it would see larger text widths
    (and larger minimum sizes) than one that does not. Normalizing to the
    offscreen platform's default (9 pt `Sans Serif`) keeps the pixel
    assertions stable no matter which tests ran before.
    """
    previous_font = QFont(qapp.font())
    font = QFont('Sans Serif')
    font.setPointSize(9)
    qapp.setFont(font)
    yield
    qapp.setFont(previous_font)


@pytest.fixture
def make_settings_combo(qapp, normalized_font):
    """Build `SettingsComboBox`es.

    Teardown destroys each (unparented) widget on the GUI thread via
    `deleteLater` plus an *explicit* delivery of the deferred-delete event
    (`processEvents()` never dispatches it in this PySide6 build) — the
    combo boxes' `currentTextChanged` lambdas capture the instance, so the
    widgets must not be left to the cyclic GC, which can run on a
    QThreadPool worker thread and deadlock the Qt connection lock (the same
    hazard the `make_captioner_form` fixture documents).
    """
    created = []

    def _make(key: str) -> SettingsComboBox:
        combo_box = SettingsComboBox(key=key)
        created.append(combo_box)
        return combo_box

    yield _make
    for combo_box in created:
        combo_box.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            combo_box, QEvent.Type.DeferredDelete)


@pytest.fixture
def make_captioner_dock(qapp, normalized_font):
    """Build a `CaptionSettingsForm` embedded the way the Auto-Captioner
    dock embeds it (a frameless, widget-resizable `QScrollArea`), inside a
    fixed-width top-level container.

    Yields `dock(width)` → `(container, form)`. Teardown destroys the trees
    on the GUI thread via `deleteLater` plus an *explicit* delivery of the
    deferred-delete event (`processEvents()` never dispatches it in this
    PySide6 build) — the form's slot connections form Python reference
    cycles, so the trees must not be left to the cyclic GC, which can run on
    a QThreadPool worker thread and deadlock the Qt connection lock (the
    same hazard the `make_captioner_form` fixture in
    `test_auto_captioner_prompt.py` documents).
    """
    created = []

    def _dock(width: int) -> tuple[QWidget, CaptionSettingsForm]:
        form = CaptionSettingsForm()
        container = QWidget()
        outer_layout = QVBoxLayout(container)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addLayout(form)
        scroll_area.setWidget(content)
        outer_layout.addWidget(scroll_area)
        container.setFixedWidth(width)
        created.append((form, container))
        return container, form

    yield _dock
    for form, container in created:
        container.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            container, QEvent.Type.DeferredDelete)
        # The form is a layout nested in the container's layout, so the
        # container's destruction already destroyed it; the explicit
        # deferred delete below only applies to forms that outlive it.
        try:
            form.deleteLater()
            QCoreApplication.instance().sendPostedEvents(
                form, QEvent.Type.DeferredDelete)
        except RuntimeError:
            pass


# --- The sizing contract ------------------------------------------------------

def test_combo_box_minimum_width_ignores_the_text(make_settings_combo):
    short = make_settings_combo('combo_width_short')
    short.setEditable(True)
    short.addItems(['a'])
    long = make_settings_combo('combo_width_long')
    long.setEditable(True)
    long.addItems([LONG_MODEL_ID])
    # Both must be *shown* first: with the default size-adjust policy the
    # minimum width only locks to the current text's width after the first
    # show event.
    short.show()
    long.show()
    QCoreApplication.processEvents()
    # The minimum width is the drop-down arrow's, independent of the text
    # (with the default policy it was the long path's ~370 px, which the
    # narrow dock could never satisfy).
    assert long.minimumSizeHint() == short.minimumSizeHint()
    assert long.minimumSizeHint().width() < 60
    # ...and the combo box grows to fill whatever width the layout gives it.
    assert long.sizePolicy().horizontalPolicy() == \
        QSizePolicy.Policy.Expanding


def test_all_captioner_combo_boxes_share_the_contract(make_captioner_dock):
    _container, form = make_captioner_dock(400)
    for combo_box in (form.model_combo_box,
                      form.caption_position_combo_box,
                      form.device_combo_box):
        assert combo_box.sizeAdjustPolicy() == \
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        assert combo_box.minimumContentsLength() == 0
        assert combo_box.sizePolicy().horizontalPolicy() == \
            QSizePolicy.Policy.Expanding


# --- The narrow dock (the reported bug) --------------------------------------

def test_model_combo_box_fits_a_narrow_captioner_dock(make_captioner_dock):
    container, form = make_captioner_dock(250)
    combo_box = form.model_combo_box
    # A local model path is in the list (the longest realistic model id —
    # local models are items in the list) and the tagger model is selected
    # (the rows it shows keep the form's minimum width below the dock's):
    # with the default size-adjust policy the combo box was pinned at the
    # model text's ~290 px width once shown, no matter which model was
    # selected.
    combo_box.addItem(LONG_MODEL_ID)
    combo_box.setCurrentText('pixai-labs/pixai-tagger-v1.0')
    container.show()
    QCoreApplication.processEvents()
    # The whole combo box — drop-down button included — stays inside the
    # 250-px dock (before the fix it was ~300 px wide and its button sat
    # ~50 px outside the visible area).
    assert combo_box.geometry().right() <= 250
    # ...and it shrank to the available width instead of keeping the text's
    # width.
    assert combo_box.width() <= 250
    container.close()


def test_model_combo_box_fills_a_wide_captioner_dock(make_captioner_dock):
    container, form = make_captioner_dock(400)
    # A long model id selected (a current *item*, so the default size-adjust
    # policy pins the combo box to its ~290 px width): ...
    form.model_combo_box.setCurrentText(
        'fancyfeast/llama-joycaption-beta-one-hf-llava')
    container.show()
    QCoreApplication.processEvents()
    combo_box = form.model_combo_box
    # ...the combo box still fills the field column's width (its `Expanding`
    # policy), it does not stop at the model id's width.
    assert combo_box.width() >= 350
    container.close()


# --- The scroll area's horizontal scrollbar -----------------------------------
#
# The other half of the narrow-dock bug: narrowing the Auto-Captioner side
# panel made the settings scroll area's horizontal scrollbar appear long
# before the dock itself stopped shrinking. The form's *minimum* width was
# pinned by elements that could not shrink:
#
# - plain form labels — a `QLabel`'s minimum width is its full text width,
#   so the longest always-visible label ("Remove tag separators in
#   captions") pinned the form's minimum width at 231 px (9 pt) / 377 px
#   (16 pt), while the dock could shrink to ~192 / ~298 px;
# - the advanced settings form lacked the basic form's `WrapAllRows`
#   row-wrap policy, so its minimum width was the widest label plus the
#   widest field ("Temperature" + the Seed row's 10-digit spin box);
# - the "Show Advanced Settings" button's full-text minimum width (a
#   `QPushButton` cannot word-wrap in this Qt build).
#
# The labels now word-wrap (their minimum width is their longest word), the
# advanced form wraps its rows like the basic form, and the toggle button's
# minimum width is capped (its text can never actually be clipped: the dock
# cannot get narrower than the "Start Auto-Captioning" button row below the
# scroll area, which is wider than the button's text).


@pytest.fixture
def make_captioner_dock_full(qapp, normalized_font):
    """Build real `AutoCaptioner` docks (standalone — `None` for the image
    model/list, which the dock only stores).

    Teardown destroys each dock on the GUI thread via `deleteLater` plus an
    *explicit* delivery of the deferred-delete event (`processEvents()`
    never dispatches it in this PySide6 build) — the dock's slot
    connections form Python reference cycles (the same hazard the
    `make_captioner_dock` fixture documents). No worker subprocess is ever
    started (no captioning run is started), so nothing else to clean up.
    """
    created = []

    def _dock() -> AutoCaptioner:
        dock = AutoCaptioner(None, None)
        created.append(dock)
        return dock

    yield _dock
    for dock in created:
        dock.close()
        dock.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            dock, QEvent.Type.DeferredDelete)


def test_captioner_form_labels_word_wrap(make_captioner_dock):
    # Every label in the settings form wraps, so no label's full text width
    # pins the form's minimum width (the hidden rows' labels are included —
    # `findChildren` does not skip hidden widgets).
    container, _form = make_captioner_dock(300)
    labels = container.findChildren(QLabel)
    assert labels
    for label in labels:
        assert label.wordWrap(), f'label {label.text()!r} does not wrap'
    container.close()


def test_every_captioner_setting_has_a_tooltip(make_captioner_dock):
    # Every settings row explains itself on hover (the tooltips mirror the
    # README's "Captioning parameters" section), including the rows hidden
    # for the initially selected model — the widgets exist regardless.
    _container, form = make_captioner_dock(300)
    settings_widgets = [
        form.model_combo_box,
        form.caption_position_combo_box,
        form.prompt_text_edit,
        form.caption_start_line_edit,
        form.remove_tag_separators_check_box,
        form.enable_thinking_check_box,
        form.reasoning_effort_combo_box,
        form.device_combo_box,
        form.load_in_4_bit_check_box,
        form.show_probabilities_check_box,
        form.min_probability_spin_box,
        form.max_tags_spin_box,
        form.tags_to_exclude_text_edit,
        form.bad_words_line_edit,
        form.forced_words_line_edit,
        form.seed_spin_box,
        form.min_new_tokens_spin_box,
        form.max_new_tokens_spin_box,
        form.num_beams_spin_box,
        form.length_penalty_spin_box,
        form.use_sampling_check_box,
        form.temperature_spin_box,
        form.top_k_spin_box,
        form.top_p_spin_box,
        form.repetition_penalty_spin_box,
        form.no_repeat_ngram_size_spin_box,
        form.n_ctx_spin_box,
        form.gpu_layers_slider,
        form.kv_cache_type_combo_box,
        form.gpu_index_spin_box,
        *form.pixai_threshold_spin_boxes.values(),
    ]
    for widget in settings_widgets:
        assert widget.toolTip(), (
            f'{type(widget).__name__} has no tooltip')


def test_narrow_captioner_dock_needs_no_horizontal_scrollbar(
        qapp, make_captioner_dock_full):
    # One model per captioning family (the row sets they show differ), the
    # advanced settings both collapsed and expanded, and both the
    # offscreen-default font and the app's default font size (16 pt, where
    # the reported bug was visible).
    states = [
        ('fancyfeast/llama-joycaption-beta-one-hf-llava', False),
        ('fancyfeast/llama-joycaption-beta-one-hf-llava', True),
        ('HauhauCS/Qwen3.8-27B-Uncensored', False),
        ('HauhauCS/Qwen3.8-27B-Uncensored', True),
        ('SmilingWolf/wd-eva02-large-tagger-v3', False),
    ]
    for model_id, _expand in states:
        assert model_id in models_list.MODELS, \
            f'{model_id} is no longer in MODELS'
    for pt in (9, 16):
        font = QFont('Sans Serif')
        font.setPointSize(pt)
        qapp.setFont(font)
        for model_id, expand in states:
            dock = make_captioner_dock_full()
            dock.show()
            QCoreApplication.processEvents()
            form = dock.caption_settings_form
            form.model_combo_box.setCurrentText(model_id)
            if expand:
                form.toggle_advanced_settings()
            QCoreApplication.processEvents()
            # The narrowest width the dock can reach in the main window is
            # its own minimum size (set by the "Start Auto-Captioning"
            # button row below the scroll area). A short fixed height keeps
            # the vertical scrollbar visible, i.e. the narrowest viewport.
            min_width = dock.minimumSizeHint().width()
            dock.setFixedWidth(min_width)
            dock.setFixedHeight(400)
            QCoreApplication.processEvents()
            scroll_area = dock.findChild(QScrollArea)
            assert scroll_area is not None
            # The scrollbar policy must stay "as needed" — the content has
            # to fit, the scrollbar must not be suppressed.
            assert scroll_area.horizontalScrollBarPolicy() == \
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            assert not scroll_area.horizontalScrollBar().isVisible(), \
                f'hscroll at the dock minimum: {model_id}, ' \
                f'advanced={expand}, {pt} pt'
            # And a little wider — still below the 428 px width the
            # scrollbar used to appear at (16 pt, default model).
            dock.setFixedWidth(min_width + 60)
            QCoreApplication.processEvents()
            assert not scroll_area.horizontalScrollBar().isVisible(), \
                f'hscroll {min_width + 60} px wide: {model_id}, ' \
                f'advanced={expand}, {pt} pt'
