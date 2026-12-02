"""
`models/image_export.py`: Export Images (copy / symlink / hard-link the
image files into a flat output folder, writing caption files next to the
exported copies).
"""
import os
from pathlib import Path

import pytest

from models.image_export import (ExportMode, ExportResult, export_images,
                                 list_existing_names, plan_export_names,
                                 unique_name)
from utils.image import Image

from tests.helpers import make_image


def _image(path: Path, tags=None, description='') -> Image:
    return Image(path=path, dimensions=None, tags=list(tags or []),
                 description=description)


# --- unique_name ----------------------------------------------------------------

def test_unique_name_untaken():
    assert unique_name('cat.jpg', set()) == 'cat.jpg'


def test_unique_name_numbered_ladder():
    assert unique_name('cat.jpg', {'cat.jpg'}) == 'cat_1.jpg'
    assert unique_name('cat.jpg', {'cat.jpg', 'cat_1.jpg'}) == 'cat_2.jpg'


def test_unique_name_is_case_insensitive():
    # `used_names` holds casefolded names (see the docstring): `Cat.jpg`
    # and `cat.jpg` collide on case-insensitive file systems. The returned
    # name keeps the input's case; only the collision check is folded.
    assert unique_name('Cat.jpg', {'cat.jpg'}) == 'Cat_1.jpg'
    assert unique_name('CAT.JPG', {'cat.jpg'}) == 'CAT_1.JPG'


def test_unique_name_without_suffix():
    assert unique_name('README', {'readme'}) == 'README_1'


def test_unique_name_uses_the_last_suffix_only():
    assert unique_name('a.tar.gz', {'a.tar.gz'}) == 'a.tar_1.gz'


# --- list_existing_names ------------------------------------------------------------

def test_list_existing_names_missing_folder_is_empty(tmp_path):
    assert list_existing_names(tmp_path / 'nope') == set()


def test_list_existing_names_file_is_empty(tmp_path):
    a_file = tmp_path / 'a.png'
    a_file.write_bytes(b'x')
    assert list_existing_names(a_file) == set()


def test_list_existing_names_casefolded(tmp_path):
    # (A subfolder: `tmp_path` itself contains the per-test XDG directories
    # created by the conftest's `isolated_env` fixture.)
    folder = tmp_path / 'folder'
    folder.mkdir()
    (folder / 'Cat.jpg').write_bytes(b'x')
    (folder / 'b.txt').write_bytes(b'x')
    assert list_existing_names(folder) == {'cat.jpg', 'b.txt'}


# --- plan_export_names ---------------------------------------------------------------

def test_plan_no_collision(tmp_path):
    image = _image(tmp_path / 'cat.jpg')
    planned, overrides = plan_export_names([image], tmp_path / 'out')
    assert [path for _image, path in planned] == [tmp_path / 'out' / 'cat.jpg']
    assert overrides == []


def test_plan_renames_collisions_within_the_export_set(tmp_path):
    # Two images with the same file name (from different folders).
    first = _image(tmp_path / 'a' / 'cat.jpg')
    second = _image(tmp_path / 'b' / 'cat.jpg')
    planned, overrides = plan_export_names([first, second], tmp_path / 'out')
    names = [path.name for _image, path in planned]
    assert names == ['cat.jpg', 'cat_1.jpg']
    assert overrides == []


def test_plan_keeps_the_name_when_it_overrides_an_existing_file(tmp_path):
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'cat.jpg').write_bytes(b'old')
    (destination / 'cat.txt').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg', tags=['t'])
    planned, overrides = plan_export_names([image], destination)
    assert planned[0][1].name == 'cat.jpg'
    # The image file and its caption file are both overridden.
    assert overrides == ['cat.jpg', 'cat.txt']


def test_plan_override_check_is_case_insensitive(tmp_path):
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'Cat.jpg').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg')
    _planned, overrides = plan_export_names([image], destination)
    assert overrides == ['cat.jpg']


def test_plan_skips_caption_overrides_when_no_text_files(tmp_path):
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'cat.txt').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg')
    _planned, overrides = plan_export_names(
        [image], destination, write_text_files=False)
    assert overrides == []


def test_plan_image_already_in_destination_is_not_an_override(tmp_path):
    image = _image(tmp_path / 'out' / 'cat.jpg')
    planned, overrides = plan_export_names([image], tmp_path / 'out')
    assert planned[0][1] == tmp_path / 'out' / 'cat.jpg'
    assert overrides == []


# --- export_images -------------------------------------------------------------------

def test_export_copy_writes_image_and_caption(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source, tags=['cat', 'dog'], description='a cat')
    destination = tmp_path / 'out'
    result = export_images([image], ', ', destination)

    assert result.failed == []
    assert result.exported_images == [destination / 'cat.jpg']
    assert result.written_text_files == [destination / 'cat.txt']
    assert result.skipped_text_files == 0
    assert (destination / 'cat.jpg').read_bytes() == source.read_bytes()
    assert (destination / 'cat.txt').read_text() == 'cat, dog\n\na cat'


def test_export_without_tags_or_description_skips_the_caption(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out')
    assert result.exported_images == [tmp_path / 'out' / 'cat.jpg']
    assert result.written_text_files == []
    assert result.skipped_text_files == 1
    assert not (tmp_path / 'out' / 'cat.txt').exists()


def test_export_no_text_files_flag(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source, tags=['t'])
    result = export_images([image], ', ', tmp_path / 'out',
                           write_text_files=False)
    assert result.written_text_files == []
    assert result.skipped_text_files == 0
    assert not (tmp_path / 'out' / 'cat.txt').exists()


def test_export_symlink(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK)
    link = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert link.is_symlink()
    assert link.resolve() == source.resolve()


def test_export_hardlink_shares_the_inode(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.HARDLINK)
    link = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert not link.is_symlink()
    assert os.stat(link).st_ino == os.stat(source).st_ino


def test_export_accepts_a_mode_string(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out', mode='Copy')
    assert result.failed == []
    assert (tmp_path / 'out' / 'cat.jpg').is_file()


def test_export_replaces_an_existing_file(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    destination = tmp_path / 'out'
    destination.mkdir()
    old = destination / 'cat.jpg'
    old.write_bytes(b'old content')
    image = _image(source, tags=['t'])
    result = export_images([image], ', ', destination)
    assert result.failed == []
    assert old.read_bytes() == source.read_bytes()


def test_export_a_directory_blocking_the_name_is_a_failure(tmp_path):
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'bad.jpg').mkdir()  # a directory in the way
    source = make_image(tmp_path / 'src' / 'bad.jpg', random=False)
    good = make_image(tmp_path / 'src' / 'good.jpg', random=False)
    result = export_images(
        [_image(source, tags=['x']),
         _image(good, tags=['y'])],
        ', ', destination)
    assert len(result.failed) == 1
    assert result.failed[0][0].path.name == 'bad.jpg'
    assert 'directory' in result.failed[0][1]
    # The other image is exported normally.
    assert destination / 'good.jpg' in result.exported_images


def test_export_creates_the_destination_folder(tmp_path):
    source = make_image(tmp_path / 'cat.jpg', random=False)
    deep = tmp_path / 'a' / 'b' / 'out'
    result = export_images([_image(source)], ', ', deep)
    assert result.failed == []
    assert (deep / 'cat.jpg').is_file()


def test_export_result_defaults():
    result = ExportResult()
    assert result.exported_images == []
    assert result.written_text_files == []
    assert result.skipped_text_files == 0
    assert result.failed == []


def test_export_image_in_the_destination_folder_keeps_its_file(tmp_path):
    # The export folder is the source folder: the image file is not
    # copied onto itself, but the caption file is (re)written.
    source = make_image(tmp_path / 'out' / 'cat.jpg', random=False)
    image = _image(source, tags=['t'])
    result = export_images([image], ', ', tmp_path / 'out')
    assert result.failed == []
    assert result.exported_images == [tmp_path / 'out' / 'cat.jpg']
    assert (tmp_path / 'out' / 'cat.txt').read_text() == 't\n\n'
