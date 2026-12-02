"""
The image-list filter:

- `FilterLineEdit.parse_filter_text` (the pyparsing grammar: the `tag:` /
  `caption:` / `desc:` / `name:` / `path:` prefixes, the numeric
  `tags:` / `chars:` / `tokens:` comparisons, `NOT` / `AND` / `OR`,
  quoting, wildcard escaping, invalid input)
- `ProxyImageListModel.does_image_match_filter` (the recursive AST
  evaluation, including the flat mixed-operator chains the grammar
  produces)
- `ProxyImageListModel` integration: `filterAcceptsRow`, `rowCount` after
  `invalidateFilter`, and the `filter_duplicates` toggle.

`widgets.image_list` is light (QtSvg + pyparsing + the filter help
dialog): no ML libraries are imported.
"""
from PySide6.QtCore import QModelIndex, Qt

from models.proxy_image_list_model import ProxyImageListModel
from utils.settings import get_tag_separator

from tests.helpers import make_duplicate, make_image


def _seed(directory, name, tags=(), description='', sub=None):
    from models.image_storage import write_caption_file

    path = directory / name if sub is None else directory / sub / name
    make_image(path)
    if tags or description:
        write_caption_file(path, list(tags), description,
                           get_tag_separator())
    return path


def _filter_directory(directory):
    """a: 3 tags, b: 2 tags, c: 1 tag (all share 'alpha'), plus an image
    in a subdirectory (for the `path:` prefix)."""
    _seed(directory, 'a.png', ['delta', 'alpha', 'charlie'], 'desc a')
    _seed(directory, 'b.png', ['bravo', 'alpha'], 'desc b')
    _seed(directory, 'c.png', ['alpha'])
    (directory / 'sub').mkdir()
    _seed(directory, 'd.png', ['omega'], 'desc d', sub='sub')


def _proxy(model, tokenizer):
    return ProxyImageListModel(model, tokenizer, model.tag_separator)


def _matches(model, proxy, filter_):
    """The file names of the loaded images that match the filter AST."""
    return sorted(image.path.name for image in model.images
                  if proxy.does_image_match_filter(image, filter_))


# --- FilterLineEdit.parse_filter_text ----------------------------------------

_FILTER_EDIT = None


def _filter_edit():
    """A single long-lived, parentless ``FilterLineEdit`` reused by every
    parse call in this module.

    Creating a fresh ``FilterLineEdit`` per call is what crashed the suite:
    Qt 6.12 starts a 160 ms clear-button fade-in animation on every
    empty<->non-empty text change, and each animation registers itself with a
    *thread-local* ``QAnimationTimer`` (``QAnimationTimer::instance`` is
    ``static thread_local``). A short-lived parentless widget is torn down by
    CPython's cyclic GC, which may run on a ``QThreadPool`` worker thread
    while a directory load's thumbnail tasks are active; the animation's
    ``unregisterAnimation`` then looks at the *worker's* (empty) timer
    instance and is never removed from the main thread's active animation
    list, leaving a dangling pointer that segfaults the next nested event
    loop (the ``waitSignal`` inside a load). Reusing one long-lived instance
    means its target widget is never destroyed mid-test, so every animation
    it starts finishes and self-deletes (``DeleteWhenStopped``) on the main
    thread. ``parse_filter_text`` only depends on the current text, so
    reusing the widget leaks no state.
    """
    global _FILTER_EDIT
    if _FILTER_EDIT is None:
        from widgets.image_list import FilterLineEdit

        _FILTER_EDIT = FilterLineEdit()
    return _FILTER_EDIT


class TestFilterLineEditParsing:

    def _parse(self, text: str):
        edit = _filter_edit()
        edit.setText(text)
        return edit.parse_filter_text()

    def test_empty_text_is_none(self):
        assert self._parse('') is None

    def test_plain_string(self):
        assert self._parse('alpha') == 'alpha'

    def test_string_prefixes(self):
        assert self._parse('tag:alpha') == ['tag', 'alpha']
        # The keys are case-insensitive.
        assert self._parse('TAG:alpha') == ['tag', 'alpha']
        assert self._parse('caption:alpha') == ['caption', 'alpha']
        assert self._parse('desc:alpha') == ['desc', 'alpha']
        assert self._parse('name:b.png') == ['name', 'b.png']
        assert self._parse('path:some/dir') == ['path', 'some/dir']

    def test_quoted_values(self):
        # Double and single quotes, with the backslash escape.
        assert self._parse('caption:"hello world"') == ['caption',
                                                        'hello world']
        assert self._parse("desc:'x y'") == ['desc', 'x y']
        assert self._parse('caption:"a\\"b"') == ['caption', 'a"b']

    def test_numeric_prefixes(self):
        assert self._parse('tags:=3') == ['tags', '=', '3']
        assert self._parse('tags:==3') == ['tags', '==', '3']
        assert self._parse('tags:!=3') == ['tags', '!=', '3']
        assert self._parse('tags:<3') == ['tags', '<', '3']
        assert self._parse('chars:>=10') == ['chars', '>=', '10']
        assert self._parse('tokens:<=10') == ['tokens', '<=', '10']
        # The keys are case-insensitive here too.
        assert self._parse('TAGS:=3') == ['tags', '=', '3']

    def test_not(self):
        assert self._parse('NOT tag:alpha') == ['NOT', ['tag', 'alpha']]

    def test_and_or_nesting_and_precedence(self):
        assert self._parse('tag:a AND tag:b') == \
            [['tag', 'a'], 'AND', ['tag', 'b']]
        # A left-associative chain is flat: [l, op, r, op, r, ...]
        # (the evaluator recurses on filter_[2:]).
        assert self._parse('tag:a AND tag:b AND tag:c') == \
            [['tag', 'a'], 'AND', ['tag', 'b'], 'AND', ['tag', 'c']]
        # AND binds tighter than OR: the OR's right side is nested.
        assert self._parse('a OR tag:b AND desc:c') == \
            ['a', 'OR', [['tag', 'b'], 'AND', ['desc', 'c']]]
        # NOT binds tighter than AND.
        assert self._parse('NOT tag:a AND tag:b') == \
            [['NOT', ['tag', 'a']], 'AND', ['tag', 'b']]
        # OR is left-associative: flat again.
        assert self._parse('tag:a OR tag:b OR tag:c') == \
            [['tag', 'a'], 'OR', ['tag', 'b'], 'OR', ['tag', 'c']]
        # A mixed-precedence chain is nested (never a flat mixed chain),
        # so the evaluator's precedence is the grammar's.
        assert self._parse('tag:a AND tag:b OR tag:c') == \
            [[['tag', 'a'], 'AND', ['tag', 'b']], 'OR', ['tag', 'c']]
        assert self._parse('NOT tag:a OR tag:b') == \
            [['NOT', ['tag', 'a']], 'OR', ['tag', 'b']]

    def test_parentheses(self):
        assert self._parse('(tag:a OR tag:b) AND tag:c') == \
            [[['tag', 'a'], 'OR', ['tag', 'b']], 'AND', ['tag', 'c']]

    def test_wildcard_escaping(self):
        # Escaped wildcards become literal bracket expressions; unescaped
        # ones are left for fnmatch.
        assert self._parse(r'tag:foo\*') == ['tag', 'foo[*]']
        assert self._parse(r'a\?b') == 'a[?]b'
        assert self._parse(r'caption:\*\?') == ['caption', '[*][?]']
        assert self._parse('tag:a*b') == ['tag', 'a*b']

    def test_invalid_input_is_none(self):
        for text in ('AND tag:a', 'tag a', 'NOT', 'a AND', '(tag:a',
                     'tag:a)', '  spaced out  '):
            assert self._parse(text) is None, text

    def test_prefix_without_value_degrades_to_plain_string(self):
        # The key plus a colon (no value) is not an error: the whole text
        # is parsed as a plain (partial caption/path) string.
        assert self._parse('tag:') == 'tag:'
        assert self._parse('tags:>') == 'tags:>'


# --- does_image_match_filter ---------------------------------------------------

class TestDoesImageMatchFilter:

    def test_plain_string_matches_caption_or_path(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        # Substring of the joined caption.
        assert _matches(model, proxy, 'alpha') == ['a.png', 'b.png',
                                                   'c.png']
        # Substring of the file path (a plain string never matches the
        # description: 'desc d' matches nothing).
        assert _matches(model, proxy, 'd.png') == ['d.png']
        assert _matches(model, proxy, 'desc d') == []
        # Wildcards in a plain string.
        assert _matches(model, proxy, '*.png') == ['a.png', 'b.png',
                                                   'c.png', 'd.png']

    def test_tag_prefix_matches_single_whole_tags(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        # The value is a full fnmatch pattern over ONE tag (no automatic
        # substring wrapping).
        assert _matches(model, proxy, ['tag', 'alpha']) == \
            ['a.png', 'b.png', 'c.png']
        assert _matches(model, proxy, ['tag', 'alp*']) == \
            ['a.png', 'b.png', 'c.png']
        assert _matches(model, proxy, ['tag', '*delta']) == ['a.png']
        assert _matches(model, proxy, ['tag', 'alp']) == []
        # A substring spanning two tags is not a single tag.
        assert _matches(model, proxy, ['tag', 'alpha, charlie']) == []

    def test_caption_prefix_matches_the_joined_caption(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, ['caption', 'alpha']) == \
            ['a.png', 'b.png', 'c.png']
        # The full joined caption of b (the tag separator is ', ').
        assert _matches(model, proxy, ['caption', 'bravo, alpha']) == \
            ['b.png']
        assert _matches(model, proxy, ['caption', '*charlie']) == ['a.png']
        # The caption is the joined tags, not the description.
        assert _matches(model, proxy, ['caption', 'desc a']) == []

    def test_desc_prefix_matches_the_description(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, ['desc', 'desc a']) == ['a.png']
        assert _matches(model, proxy, ['desc', 'desc ']) == \
            ['a.png', 'b.png', 'd.png']
        assert _matches(model, proxy, ['desc', 'zzz']) == []

    def test_name_prefix_matches_the_file_name(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, ['name', 'a.png']) == ['a.png']
        assert _matches(model, proxy, ['name', 'd']) == ['d.png']
        assert _matches(model, proxy, ['name', '*.png']) == \
            ['a.png', 'b.png', 'c.png', 'd.png']

    def test_path_prefix_matches_the_full_path(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, ['path', 'sub']) == ['d.png']
        assert _matches(model, proxy, ['path', 'd.png']) == ['d.png']
        assert _matches(model, proxy, ['path', 'zzz']) == []

    def test_not(self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, ['NOT', ['tag', 'bravo']]) == \
            ['a.png', 'c.png', 'd.png']
        # NOT on a plain string.
        assert _matches(model, proxy, ['NOT', 'alpha']) == ['d.png']

    def test_and(self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, [['tag', 'alpha'], 'AND',
                                       ['tag', 'charlie']]) == ['a.png']
        # A plain string as the left operand.
        assert _matches(model, proxy, ['charlie', 'AND',
                                       ['tag', 'alpha']]) == ['a.png']
        # No image matches all three tags.
        assert _matches(model, proxy, [['tag', 'alpha'], 'AND',
                                       ['tag', 'charlie'], 'AND',
                                       ['tag', 'bravo']]) == []

    def test_or(self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert _matches(model, proxy, [['tag', 'bravo'], 'OR',
                                       ['tag', 'charlie']]) == \
            ['a.png', 'b.png']
        # A plain string as the right operand; nothing matches 'zzz'.
        assert _matches(model, proxy, ['alpha', 'OR', 'zzz']) == \
            ['a.png', 'b.png', 'c.png']

    def test_precedence_and_flat_chains(
            self, image_list_model, load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        # ('alpha' plain substring: a, b, c) OR (tag:bravo AND
        # tag:charlie: a) -> a, b, c.
        assert _matches(model, proxy, ['alpha', 'OR', [['tag', 'bravo'],
                                                       'AND',
                                                       ['tag', 'charlie']]]) \
            == ['a.png', 'b.png', 'c.png']
        # The parser's nested mixed-precedence shape (for
        # `tag:bravo AND tag:charlie OR tag:omega`): no image has both
        # bravo and charlie, so only omega's image matches.
        assert _matches(model, proxy, [[['tag', 'bravo'], 'AND',
                                        ['tag', 'charlie']], 'OR',
                                       ['tag', 'omega']]) == ['d.png']
        # Same shape with an image matching both sides: (alpha AND
        # charlie) OR omega -> a and d.
        assert _matches(model, proxy, [[['tag', 'alpha'], 'AND',
                                        ['tag', 'charlie']], 'OR',
                                       ['tag', 'omega']]) == \
            ['a.png', 'd.png']
        # A flat chain of one operator type: (alpha AND charlie) AND
        # bravo -> no image has all three.
        assert _matches(model, proxy, [['tag', 'alpha'], 'AND',
                                       ['tag', 'charlie'], 'AND',
                                       ['tag', 'bravo']]) == []
        # A single-element list unwraps to its element.
        assert _matches(model, proxy, [['tag', 'alpha']]) == \
            ['a.png', 'b.png', 'c.png']

    def test_numeric_comparisons(self, image_list_model, load_images,
                                 clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        # Tag counts: a 3, b 2, c 1, d 1.
        assert _matches(model, proxy, ['tags', '=', 3]) == ['a.png']
        assert _matches(model, proxy, ['tags', '==', '2']) == ['b.png']
        assert _matches(model, proxy, ['tags', '!=', 2]) == \
            ['a.png', 'c.png', 'd.png']
        assert _matches(model, proxy, ['tags', '<', 2]) == \
            ['c.png', 'd.png']
        assert _matches(model, proxy, ['tags', '>', 2]) == ['a.png']
        assert _matches(model, proxy, ['tags', '<=', 2]) == \
            ['b.png', 'c.png', 'd.png']
        assert _matches(model, proxy, ['tags', '>=', 2]) == \
            ['a.png', 'b.png']

        # Caption lengths (', ' separator): a 21, b 12, c 5, d 5.
        assert _matches(model, proxy, ['chars', '>=', 12]) == \
            ['a.png', 'b.png']
        assert _matches(model, proxy, ['chars', '<=', 5]) == \
            ['c.png', 'd.png']
        assert _matches(model, proxy, ['chars', '=', 21]) == ['a.png']

        # Token counts (CLIP ViT-B/32, minus BOS + endoftext); the values
        # come from the tokenizer (covered by test_clip_tokenizer.py), the
        # assertion is on the filter's plumbing.
        def token_count(caption):
            return len(clip_tokenizer(caption).input_ids) - 2

        counts = {
            'a.png': token_count('delta, alpha, charlie'),
            'b.png': token_count('bravo, alpha'),
            'c.png': token_count('alpha'),
            'd.png': token_count('omega'),
        }
        most, least = max(counts.values()), min(counts.values())
        assert _matches(model, proxy, ['tokens', '>=', most]) == \
            sorted(name for name, count in counts.items()
                   if count >= most)
        assert _matches(model, proxy, ['tokens', '<=', least]) == \
            sorted(name for name, count in counts.items()
                   if count <= least)
        assert _matches(model, proxy, ['tokens', '!=', least]) == \
            sorted(name for name, count in counts.items()
                   if count != least)


# --- ProxyImageListModel integration -------------------------------------------

class TestProxyIntegration:

    def test_filter_accepts_row_and_row_count(self, image_list_model,
                                              load_images, clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        assert proxy.rowCount() == 4
        proxy.filter = ['tag', 'bravo']
        proxy.invalidateFilter()
        assert proxy.rowCount() == 1
        image = proxy.index(0, 0).data(Qt.ItemDataRole.UserRole)
        assert image.path.name == 'b.png'
        # filterAcceptsRow is the per-row decision the proxy made (in
        # source-model order).
        assert [proxy.filterAcceptsRow(row, QModelIndex())
                for row in range(model.rowCount())] == [False, True,
                                                        False, False]
        # A cleared filter shows everything again.
        proxy.filter = None
        proxy.invalidateFilter()
        assert proxy.rowCount() == 4

    def test_is_image_visible(self, image_list_model, load_images,
                              clip_tokenizer):
        model = load_images(_filter_directory)
        proxy = _proxy(model, clip_tokenizer)
        proxy.filter = ['tag', 'bravo']
        by_name = {image.path.name: image for image in model.images}
        assert proxy.is_image_visible(by_name['b.png'])
        assert not proxy.is_image_visible(by_name['a.png'])
        assert proxy.is_image_in_filtered_images(by_name['b.png'])
        assert not proxy.is_image_in_filtered_images(by_name['c.png'])

    def test_filter_duplicates_toggle(self, image_list_model, load_images,
                                      clip_tokenizer):
        def populate(directory):
            source = make_image(directory / 'p.png')
            make_duplicate(source, directory / 'q.png')
            make_image(directory / 'u.png')

        model = load_images(populate)
        proxy = _proxy(model, clip_tokenizer)
        assert [image.duplicate_count for image in model.images] == [
            2, 2, 0]
        # Off: everything is shown.
        assert proxy.rowCount() == 3
        proxy.filter_duplicates = True
        proxy.invalidateFilter()
        # On: only the duplicate group (both copies).
        assert proxy.rowCount() == 2
        assert sorted(proxy.index(row, 0).data(Qt.ItemDataRole.UserRole)
                      .path.name for row in range(proxy.rowCount())) == \
            ['p.png', 'q.png']
        # The toggle combines with the text filter: the name match only
        # keeps the duplicate copies.
        proxy.filter = ['name', 'u.png']
        proxy.invalidateFilter()
        assert proxy.rowCount() == 0
        proxy.filter = ['name', 'png']
        proxy.invalidateFilter()
        assert proxy.rowCount() == 2
        # Off again: everything.
        proxy.filter_duplicates = False
        proxy.invalidateFilter()
        assert proxy.rowCount() == 3
