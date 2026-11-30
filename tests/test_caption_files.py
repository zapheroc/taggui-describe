"""
`models/image_storage.read_caption_file` / `write_caption_file`: the
historical `<image>.txt` caption format (tags joined by the tag separator,
a blank line, the description).
"""
from models.image_storage import read_caption_file, write_caption_file


def test_round_trip(tmp_path):
    image_path = tmp_path / 'cat.png'
    caption_path = write_caption_file(image_path, ['cat', 'dog'], 'a cat',
                                      ', ')
    assert caption_path == tmp_path / 'cat.txt'
    assert caption_path.read_text() == 'cat, dog\n\na cat'
    assert read_caption_file(image_path, ', ') == (['cat', 'dog'], 'a cat')


def test_round_trip_empty_data(tmp_path):
    image_path = tmp_path / 'cat.png'
    write_caption_file(image_path, [], '', ', ')
    assert read_caption_file(image_path, ', ') == ([], '')


def test_round_trip_tags_only(tmp_path):
    image_path = tmp_path / 'cat.png'
    write_caption_file(image_path, ['cat'], '', ',')
    assert read_caption_file(image_path, ',') == (['cat'], '')


def test_missing_caption_file_is_empty(tmp_path):
    assert read_caption_file(tmp_path / 'nope.png', ', ') == ([], '')


def test_directory_instead_of_file_is_empty(tmp_path):
    # `is_file()` is False for a directory named `cat.txt`.
    (tmp_path / 'cat.txt').mkdir()
    assert read_caption_file(tmp_path / 'cat.png', ', ') == ([], '')


def test_read_strips_whitespace_and_empty_parts(tmp_path):
    caption = tmp_path / 'cat.txt'
    caption.write_text('  cat ,,  dog ,  \n\n  a cat  \n', encoding='utf-8')
    assert read_caption_file(tmp_path / 'cat.png', ',') == \
        (['cat', 'dog'], 'a cat')


def test_read_without_separator_line(tmp_path):
    caption = tmp_path / 'cat.txt'
    caption.write_text('cat, dog', encoding='utf-8')
    assert read_caption_file(tmp_path / 'cat.png', ', ') == (
        ['cat', 'dog'], '')


def test_read_with_empty_tags_line(tmp_path):
    caption = tmp_path / 'cat.txt'
    caption.write_text('\n\na description', encoding='utf-8')
    assert read_caption_file(tmp_path / 'cat.png', ', ') == \
        ([], 'a description')


def test_read_extra_blank_lines_after_the_separator(tmp_path):
    caption = tmp_path / 'cat.txt'
    caption.write_text('cat\n\n\n\na description', encoding='utf-8')
    assert read_caption_file(tmp_path / 'cat.png', ', ') == (
        ['cat'], 'a description')


def test_read_with_a_single_character_separator(tmp_path):
    image_path = tmp_path / 'cat.png'
    write_caption_file(image_path, ['cat', 'dog'], 'd', ',')
    assert read_caption_file(image_path, ',') == (['cat', 'dog'], 'd')


def test_malformed_utf8_never_raises(tmp_path):
    caption = tmp_path / 'cat.txt'
    # An invalid UTF-8 sequence in the middle of the tags line.
    caption.write_bytes(b'cat, \xff\xfe dog\n\n\x80desc')
    tags, description = read_caption_file(tmp_path / 'cat.png', ', ')
    assert tags[0] == 'cat'
    assert len(tags) == 2
    assert 'desc' in description
