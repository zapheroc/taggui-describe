"""
The pure helpers of the auto-captioning run:

- `captioning_thread.add_caption_to_tags` / `add_caption_to_description`
  (how a generated caption is folded into an image, per `CaptionPosition`)
- `captioning_thread.format_duration`
- `auto_captioning_model.AutoCaptioningModel` template handling
  (`{tags}`, `{name}`, `{directory}`/`{folder}`, escaping)
"""
from pathlib import Path

from auto_captioning.auto_captioning_model import AutoCaptioningModel
from auto_captioning.captioning_thread import (add_caption_to_description,
                                               add_caption_to_tags,
                                               format_duration)
from utils.enums import CaptionPosition
from utils.image import Image

CP = CaptionPosition


def _image(tags=None, description='') -> Image:
    return Image(path=Path('/some/dir/cat_001.png'), dimensions=None,
                 tags=list(tags or []), description=description)


# --- add_caption_to_tags ------------------------------------------------------

def test_add_caption_empty_caption_returns_the_same_list():
    tags = ['cat']
    for position in CP:
        assert add_caption_to_tags(tags, '', position, ', ') is tags


def test_add_caption_before_first_tag():
    tags = ['a', 'b']
    result = add_caption_to_tags(tags, 'x, y', CP.BEFORE_FIRST_TAG, ', ')
    assert result == ['x', 'y', 'a', 'b']
    assert tags == ['a', 'b']  # the original list is not mutated


def test_add_caption_after_last_tag():
    assert add_caption_to_tags(['a', 'b'], 'x', CP.AFTER_LAST_TAG,
                               ', ') == ['a', 'b', 'x']


def test_add_caption_overwrite_first_tag():
    # The first tag is replaced by all the caption tags.
    assert add_caption_to_tags(['a', 'b'], 'x, y',
                               CP.OVERWRITE_FIRST_TAG, ', ') == ['x', 'y', 'b']
    assert add_caption_to_tags([], 'x', CP.OVERWRITE_FIRST_TAG,
                               ', ') == ['x']


def test_add_caption_overwrite_all_tags():
    assert add_caption_to_tags(['a', 'b'], 'x, y',
                               CP.OVERWRITE_ALL_TAGS, ', ') == ['x', 'y']


def test_add_caption_description_positions_leave_tags_untouched():
    tags = ['a']
    for position in (CP.BEFORE_DESCRIPTION, CP.AFTER_DESCRIPTION,
                     CP.OVERWRITE_DESCRIPTION, CP.DO_NOT_ADD):
        assert add_caption_to_tags(tags, 'x', position, ', ') == ['a']


def test_add_caption_splits_on_the_given_tag_separator():
    # The separator is a parameter (the run-start one), never read from
    # the live settings here — see `add_caption_to_tags`' docstring.
    assert add_caption_to_tags([], 'x,y', CP.AFTER_LAST_TAG, ',') == ['x', 'y']


# --- add_caption_to_description ------------------------------------------------

def test_add_description_empty_caption_is_none():
    for position in CP:
        assert add_caption_to_description('old', '', position) is None


def test_add_description_before():
    assert add_caption_to_description('', 'new',
                                      CP.BEFORE_DESCRIPTION) == 'new'
    assert add_caption_to_description('old', 'new',
                                      CP.BEFORE_DESCRIPTION) == 'new old'


def test_add_description_after():
    assert add_caption_to_description('', 'new',
                                      CP.AFTER_DESCRIPTION) == 'new'
    assert add_caption_to_description('old', 'new',
                                      CP.AFTER_DESCRIPTION) == 'old new'


def test_add_description_overwrite():
    assert add_caption_to_description('old', 'new',
                                      CP.OVERWRITE_DESCRIPTION) == 'new'


def test_add_description_tag_positions_are_none():
    for position in (CP.BEFORE_FIRST_TAG, CP.AFTER_LAST_TAG,
                     CP.OVERWRITE_FIRST_TAG, CP.OVERWRITE_ALL_TAGS,
                     CP.DO_NOT_ADD):
        assert add_caption_to_description('old', 'new', position) is None


# --- format_duration ------------------------------------------------------------

def test_format_duration_seconds():
    assert format_duration(0) == '0.0 seconds'
    assert format_duration(59.9) == '59.9 seconds'


def test_format_duration_minutes():
    assert format_duration(60) == '1.0 minutes'
    assert format_duration(3599) == '60.0 minutes'


def test_format_duration_hours():
    assert format_duration(3600) == '1.0 hours'
    assert format_duration(86399) == '24.0 hours'


def test_format_duration_days():
    assert format_duration(86400) == '1.0 days'
    assert format_duration(216000) == '2.5 days'  # 2.5 days


# --- prompt templates ------------------------------------------------------------

def _make_model(prompt, default_prompt='', format_fn=None) -> AutoCaptioningModel:
    """A concrete model without any real backend (only the pure prompt
    handling is exercised). A fresh class per call: class-level overrides
    must not leak between tests."""
    class Model(AutoCaptioningModel):
        def get_error_message(self):
            return None

        def load_processor_and_model(self):
            pass

        def get_model_inputs(self, image_prompt, image):
            return None

        def generate_caption(self, model_inputs, image_prompt):
            return None

        @staticmethod
        def get_default_prompt():
            return default_prompt

        @staticmethod
        def format_prompt(p):
            return format_fn(p) if format_fn is not None else p

    return Model(None, {
        'model_id': 'stub',
        'prompt': prompt,
        'remove_tag_separators': False,
    })


def test_template_variables_are_substituted():
    model = _make_model('Tags: {tags} | file {name} | in {directory} '
                        'aka {folder}')
    prompt = model.get_image_prompt(_image(tags=['cat', 'outdoors']))
    assert prompt == ('Tags: cat, outdoors | file cat_001 | in dir aka dir')


def test_template_variables_are_case_insensitive():
    model = _make_model('{TAGS} {Name}')
    assert model.get_image_prompt(_image(tags=['cat'])) == 'cat cat_001'


def test_unknown_template_variable_becomes_empty():
    model = _make_model('a {no_such_variable} b')
    assert model.get_image_prompt(_image()) == 'a  b'


def test_escaped_braces_are_not_substituted():
    model = _make_model('literal \\{tags\\} and {name}')
    assert model.get_image_prompt(_image(tags=['x'])) == \
        'literal {tags} and cat_001'


def test_empty_prompt_falls_back_to_the_default_prompt():
    model = _make_model('', default_prompt='Describe: {tags}')
    # The default prompt is substituted like the user-supplied one (a
    # future default containing template variables must not be sent
    # literally).
    assert model.get_image_prompt(_image(tags=['cat'])) == 'Describe: cat'
    # The *raw* default is what is remembered on the model — the
    # substitution happens per image, never baked into the stored prompt.
    assert model.prompt == 'Describe: {tags}'


def test_default_prompt_is_substituted_per_image():
    # Two images through one model: each gets its own substitution (the
    # stored default must not carry the first image's values).
    model = _make_model('', default_prompt='{name}: {tags}')
    assert model.get_image_prompt(
        _image(tags=['cat'])) == 'cat_001: cat'
    assert model.get_image_prompt(
        Image(path=Path('/other/dir/dog_002.png'), dimensions=None,
              tags=['dog'], description='')) == 'dog_002: dog'


def test_format_prompt_is_applied_last():
    model = _make_model('{name}',
                        format_fn=lambda prompt: f'<{prompt}>')
    assert model.get_image_prompt(_image()) == '<cat_001>'
