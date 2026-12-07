"""
The Auto-Captioner's user-resizable prompt box.

The prompt box is a short (4-line) text edit by default; the thin grip strip
under it is dragged up/down to resize the box to whatever height the user
wants (never shorter than 2 lines), and the height is remembered in the
`prompt_box_height` setting.
"""
import pytest
from PySide6.QtCore import (QCoreApplication, QEvent, QPointF, QPoint, Qt)
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QPlainTextEdit

from widgets.auto_captioner import (PROMPT_DEFAULT_LINES, PROMPT_MIN_LINES,
                                    CaptionSettingsForm, PromptResizeGrip,
                                    set_text_edit_height)


@pytest.fixture
def make_captioner_form(qapp):
    """Build `CaptionSettingsForm`s (the Auto-Captioner's settings form).

    Teardown destroys each (unparented) widget tree on the GUI thread via
    `deleteLater` plus an *explicit* delivery of the deferred-delete event
    (`processEvents()` never dispatches it in this PySide6 build) — the
    form's slot connections form a Python reference cycle, so the trees
    must not be left to the cyclic GC, which can run on a QThreadPool
    worker thread, where `~QObject` takes Qt's connection lock while
    shiboken re-ensures the GIL: an ABBA deadlock with the next test's
    `QObject::connect`.
    """
    created = []

    def _make() -> CaptionSettingsForm:
        form = CaptionSettingsForm()
        created.append(form)
        return form

    yield _make
    for form in created:
        form.deleteLater()
        QCoreApplication.instance().sendPostedEvents(
            form, QEvent.Type.DeferredDelete)


def _reference_height(line_count: int) -> int:
    """The fixed height `set_text_edit_height` gives a fresh box of
    `line_count` lines — the same formula the prompt box uses, so the
    expected heights stay correct if that formula changes. A fixed height
    reads back as the widget's minimum height (there is no `fixedHeight()`
    getter)."""
    sample = QPlainTextEdit()
    set_text_edit_height(sample, line_count)
    return sample.minimumHeight()


def _drag_grip(grip: PromptResizeGrip, dy: int):
    """Simulate a left-button drag on the grip: press at its center, move
    the cursor by `dy` pixels in global Y (in 1-px steps), release.

    The events are sent straight to the grip instead of being routed
    through a window's hit test, so the drag logic is exercised
    deterministically offscreen (the grip's `grabMouse` keeps the grip
    receiving the moves in real use).
    """
    local = QPointF(grip.width() / 2, grip.height() / 2)
    # Keep the running position as a QPointF: this PySide6 build has no
    # `QPoint + QPointF` operator.
    global_pos = QPointF(
        grip.mapToGlobal(QPoint(int(local.x()), int(local.y()))))
    press = QMouseEvent(QEvent.Type.MouseButtonPress, local, global_pos,
                        Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, press)
    step = 1 if dy >= 0 else -1
    for i in range(1, abs(dy) + 1):
        position = global_pos + QPointF(0, step * i)
        move = QMouseEvent(QEvent.Type.MouseMove, local, position,
                           Qt.MouseButton.NoButton,
                           Qt.MouseButton.LeftButton,
                           Qt.KeyboardModifier.NoModifier)
        QCoreApplication.sendEvent(grip, move)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, local,
                          global_pos + QPointF(0, dy),
                          Qt.MouseButton.LeftButton,
                          Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, release)


def _press_and_release(grip: PromptResizeGrip):
    """A plain click on the grip (press + release, no move)."""
    local = QPointF(grip.width() / 2, grip.height() / 2)
    global_pos = grip.mapToGlobal(QPoint(int(local.x()), int(local.y())))
    press = QMouseEvent(QEvent.Type.MouseButtonPress, local, global_pos,
                        Qt.MouseButton.LeftButton,
                        Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, press)
    release = QMouseEvent(QEvent.Type.MouseButtonRelease, local, global_pos,
                          Qt.MouseButton.LeftButton,
                          Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    QCoreApplication.sendEvent(grip, release)


# --- Default state -----------------------------------------------------------

def test_prompt_box_starts_at_the_default_height(make_captioner_form, settings):
    form = make_captioner_form()
    assert form.prompt_text_edit.minimumHeight() == \
        _reference_height(PROMPT_DEFAULT_LINES)
    # (Read without a type hint: `type=int` yields 0, not None, for a
    # missing key.)
    assert settings.value('prompt_box_height') is None


def test_prompt_row_is_visible_for_the_default_model(make_captioner_form):
    # The default model is a transformers captioner (it has a prompt row);
    # the box and its grip share one row.
    form = make_captioner_form()
    assert not form.prompt_box.isHidden()
    assert form.prompt_resize_grip.isVisibleTo(form.prompt_box)


# --- Dragging ----------------------------------------------------------------

def test_drag_down_grows_the_box_and_persists(make_captioner_form, settings):
    form = make_captioner_form()
    start = form.prompt_text_edit.minimumHeight()
    _drag_grip(form.prompt_resize_grip, 40)
    assert form.prompt_text_edit.minimumHeight() == start + 40
    assert settings.value('prompt_box_height', type=int) == start + 40


def test_drag_up_shrinks_the_box(make_captioner_form, settings):
    form = make_captioner_form()
    start = form.prompt_text_edit.minimumHeight()
    _drag_grip(form.prompt_resize_grip, -20)
    assert form.prompt_text_edit.minimumHeight() == start - 20
    assert settings.value('prompt_box_height', type=int) == start - 20


def test_drag_up_is_clamped_to_the_minimum(make_captioner_form, settings):
    form = make_captioner_form()
    _drag_grip(form.prompt_resize_grip, -10_000)
    assert form.prompt_text_edit.minimumHeight() == \
        _reference_height(PROMPT_MIN_LINES)
    assert settings.value('prompt_box_height', type=int) == \
        _reference_height(PROMPT_MIN_LINES)


def test_a_plain_click_on_the_grip_is_harmless(make_captioner_form, settings):
    form = make_captioner_form()
    start = form.prompt_text_edit.minimumHeight()
    _press_and_release(form.prompt_resize_grip)
    assert form.prompt_text_edit.minimumHeight() == start
    assert settings.value('prompt_box_height', type=int) == start


# --- Persistence -------------------------------------------------------------

def test_saved_height_is_applied(make_captioner_form, settings):
    saved = _reference_height(PROMPT_DEFAULT_LINES) + 123
    settings.setValue('prompt_box_height', saved)
    form = make_captioner_form()
    assert form.prompt_text_edit.minimumHeight() == saved


def test_saved_height_below_the_minimum_is_clamped(make_captioner_form, settings):
    settings.setValue('prompt_box_height', 1)
    form = make_captioner_form()
    assert form.prompt_text_edit.minimumHeight() == \
        _reference_height(PROMPT_MIN_LINES)


def test_grip_paints_its_lines(make_captioner_form):
    # The strip must be visible (the three centered grip lines), not an
    # empty 8-px sliver.
    form = make_captioner_form()
    grip = form.prompt_resize_grip
    grip.resize(100, 8)
    blank = QImage(100, 8, QImage.Format.Format_ARGB32_Premultiplied)
    blank.fill(0)
    drawn = QImage(100, 8, QImage.Format.Format_ARGB32_Premultiplied)
    drawn.fill(0)
    grip.render(drawn)
    assert drawn != blank


# --- The prompt setting and the settings contract ----------------------------

def test_get_caption_settings_still_returns_the_prompt(make_captioner_form):
    form = make_captioner_form()
    form.prompt_text_edit.setPlainText('a {tags} prompt')
    assert form.get_caption_settings()['prompt'] == 'a {tags} prompt'


def test_model_without_prompt_hides_box_and_grip(make_captioner_form):
    form = make_captioner_form()
    start = form.prompt_text_edit.minimumHeight()
    # Switch to a tagger (no prompt row): the box and its grip go away
    # together...
    form.model_combo_box.setCurrentText(
        'SmilingWolf/wd-eva02-large-tagger-v3')
    assert form.prompt_box.isHidden()
    # ...and come back with the height preserved.
    form.model_combo_box.setCurrentText('microsoft/Florence-2-large')
    assert not form.prompt_box.isHidden()
    assert form.prompt_text_edit.minimumHeight() == start
