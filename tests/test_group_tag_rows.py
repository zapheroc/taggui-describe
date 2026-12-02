"""
`widgets/group_tags_panel.compute_tag_rows`: the (tag, count) rows behind the
grouped tags view of multi-image (variant) selections.
"""
from pathlib import Path

from utils.image import Image
from widgets.group_tags_panel import compute_tag_rows


def _image(*tags) -> Image:
    return Image(path=Path('/x/a.png'), dimensions=None, tags=list(tags))


def test_empty_selection():
    assert compute_tag_rows([]) == ([], 0)


def test_single_image():
    rows, total = compute_tag_rows([_image('cat', 'outdoors')])
    assert total == 1
    assert rows == [('cat', 1), ('outdoors', 1)]


def test_first_appearance_order_is_stable():
    # The order is the first appearance across the selection, not the
    # alphabetical or the count order.
    rows, total = compute_tag_rows([
        _image('b', 'a'),
        _image('c', 'a'),
    ])
    assert total == 2
    assert rows == [('b', 1), ('a', 2), ('c', 1)]


def test_count_is_per_image_with_in_image_dedup():
    # A tag repeated on one image counts once for that image.
    rows, total = compute_tag_rows([
        _image('cat', 'cat', 'dog'),
        _image('cat'),
    ])
    assert total == 2
    assert rows == [('cat', 2), ('dog', 1)]


def test_common_tag_has_count_equal_to_total():
    rows, total = compute_tag_rows([
        _image('same', 'x'),
        _image('same', 'y'),
        _image('same', 'z'),
    ])
    assert total == 3
    by_tag = dict(rows)
    assert by_tag['same'] == total          # common
    assert by_tag['x'] == 1                 # difference
    assert by_tag['y'] == 1
    assert by_tag['z'] == 1


def test_images_are_not_mutated():
    image = _image('cat')
    compute_tag_rows([image, image])
    assert image.tags == ['cat']
