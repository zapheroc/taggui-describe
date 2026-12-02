"""
The Images pane's resolution badge: the small 'WxH' overlay painted on the
bottom-left corner of each row's thumbnail.

The appearance settings (`image_list_show_resolution_badge`,
`image_list_resolution_badge_font_size`, `image_list_resolution_badge_
transparency`) are applied live from the Settings dialog — the same
mechanism as the grid page/count overlay — so the tests exercise the
delegate's style plumbing and a rendered comparison of the list with the
badge on and off.
"""
import time

from PySide6.QtCore import QCoreApplication, QSettings, Qt
from PySide6.QtGui import QPixmap

from tests.helpers import make_image


def test_defaults(qapp):
    from utils.settings import DEFAULT_SETTINGS
    assert DEFAULT_SETTINGS['image_list_show_resolution_badge'] is True
    assert DEFAULT_SETTINGS['image_list_resolution_badge_font_size'] == 10
    assert DEFAULT_SETTINGS['image_list_resolution_badge_transparency'] == 55


def test_delegate_initializes_from_defaults(qapp):
    from widgets.image_list import ImageListItemDelegate
    delegate = ImageListItemDelegate()
    assert delegate.show_badge is True
    assert delegate.badge_font_size == 10
    # round(255 * 45 / 100) = round(114.75) = 115.
    assert delegate.badge_background_alpha == 115


def test_transparency_to_alpha(qapp):
    from widgets.image_list import ImageListItemDelegate
    to_alpha = ImageListItemDelegate.transparency_to_alpha
    assert to_alpha(0) == 255
    assert to_alpha(100) == 0
    # 55% transparency (the default) is 45% opacity: round(255 * 45 / 100).
    assert to_alpha(55) == 115
    # Out-of-range values are clamped to 0-100.
    assert to_alpha(-20) == 255
    assert to_alpha(130) == 0


def test_set_badge_style(qapp):
    from widgets.image_list import ImageListItemDelegate
    delegate = ImageListItemDelegate()
    delegate.set_badge_style(14, 0, show_badge=False)
    assert delegate.badge_font_size == 14
    assert delegate.badge_background_alpha == 255
    assert delegate.show_badge is False
    # The font size is clamped to at least 1, and `show_badge` defaults to
    # True.
    delegate.set_badge_style(0, 100)
    assert delegate.badge_font_size == 1
    assert delegate.badge_background_alpha == 0
    assert delegate.show_badge is True


def test_view_delegate_uses_the_saved_settings(main_window):
    """The view applies the saved badge settings at construction (the
    delegate itself only knows the defaults)."""
    from PySide6.QtCore import QEvent

    from utils.settings import get_settings
    get_settings().setValue('image_list_show_resolution_badge', False)
    get_settings().setValue('image_list_resolution_badge_font_size', 13)
    # A fresh view reads the settings in its constructor...
    from widgets.image_list import ImageListView
    view = ImageListView(main_window,
                         main_window.proxy_image_list_model,
                         ', ', 200)
    assert view.item_delegate.show_badge is False
    assert view.item_delegate.badge_font_size == 13
    assert view.item_delegate.badge_background_alpha == 115
    # Destroy the extra view now (on the GUI thread, the model still
    # alive): the `main_window` fixture destroys the model before the
    # window, and a view left referencing the destroyed model would die
    # with the window instead.
    view.deleteLater()
    QCoreApplication.instance().sendPostedEvents(view,
                                                 QEvent.Type.DeferredDelete)


def test_refresh_resolution_badge_style_applies_settings(main_window):
    settings = QSettings('taggui', 'taggui')
    settings.setValue('image_list_show_resolution_badge', False)
    settings.setValue('image_list_resolution_badge_font_size', 13)
    settings.setValue('image_list_resolution_badge_transparency', 40)
    view = main_window.image_list.list_view
    view.refresh_resolution_badge_style()
    delegate = view.item_delegate
    assert delegate.show_badge is False
    assert delegate.badge_font_size == 13
    # round(255 * 60 / 100) = 153.
    assert delegate.badge_background_alpha == 153


def test_main_window_slot_refreshes_the_view(main_window):
    """`MainWindow.refresh_image_list_resolution_badge_style` (the slot the
    Settings dialog's change signal is connected to) reaches the view's
    delegate."""
    settings = QSettings('taggui', 'taggui')
    settings.setValue('image_list_show_resolution_badge', False)
    settings.setValue('image_list_resolution_badge_transparency', 0)
    main_window.refresh_image_list_resolution_badge_style()
    delegate = main_window.image_list.list_view.item_delegate
    assert delegate.show_badge is False
    assert delegate.badge_background_alpha == 255


def _load_one_image(main_window, tmp_path, qtbot):
    """Load a directory with a single 64x48 image into the window's model
    and wait for the load and its thumbnail (the badge needs both)."""
    directory = tmp_path / 'images'
    directory.mkdir()
    make_image(directory / 'a.png', random=False, size=(64, 48))
    model = main_window.image_list_model
    blocker = qtbot.waitSignal(model.directory_loaded, timeout=120_000)
    main_window.load_directory(directory)
    blocker.wait()
    image = model.data(model.index(0, 0), Qt.ItemDataRole.UserRole)
    # The thumbnail is generated by a background worker after the metadata
    # load; wait for it.
    deadline = time.monotonic() + 30
    while image.thumbnail is None and time.monotonic() < deadline:
        QCoreApplication.processEvents()
    assert image.thumbnail is not None
    return image


def _render_viewport(view) -> QPixmap:
    QCoreApplication.processEvents()
    pixmap = QPixmap(view.viewport().size())
    view.viewport().render(pixmap)
    return pixmap


def test_badge_paints_only_on_the_thumbnail_column(main_window, tmp_path,
                                                   qtbot):
    """With the badge on (the default), rendering the list differs from the
    badge-off rendering, and the difference is confined to the row's
    thumbnail column: the text column and the status indicators are
    untouched."""
    image = _load_one_image(main_window, tmp_path, qtbot)
    view = main_window.image_list.list_view
    view.doItemsLayout()
    QCoreApplication.processEvents()
    proxy_index = view.model().index(0, 0)
    row_rect = view.visualRect(proxy_index)
    assert row_rect.height() > 0
    # The same rect the delegate's `paint` computes for the thumbnail.
    icon_size = image.thumbnail.actualSize(view.iconSize())
    icon_column_right = row_rect.left() + icon_size.width()

    settings = QSettings('taggui', 'taggui')
    settings.setValue('image_list_show_resolution_badge', True)
    view.refresh_resolution_badge_style()
    on_image = _render_viewport(view).toImage()

    settings.setValue('image_list_show_resolution_badge', False)
    view.refresh_resolution_badge_style()
    off_image = _render_viewport(view).toImage()

    assert on_image.size() == off_image.size()
    differing_pixels = 0
    out_of_column = 0
    for y in range(row_rect.top(), row_rect.bottom() + 1):
        for x in range(row_rect.left(), row_rect.right() + 1):
            if on_image.pixel(x, y) != off_image.pixel(x, y):
                differing_pixels += 1
                if x >= icon_column_right:
                    out_of_column += 1
    # The badge actually changed something...
    assert differing_pixels > 0
    # ...and only within the thumbnail column.
    assert out_of_column == 0
