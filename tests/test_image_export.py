"""
`models/image_export.py`: Export Images (copy / symlink / hard-link the
image files into a flat output folder, writing caption files next to the
exported copies), and the Write Text Files caption export (a `<stem>.txt`
written next to each image, holding its tags, its description, or both).
"""
import os
from pathlib import Path

import pytest

from models.image_export import (CaptionContent, ExportMode, ExportResult,
                                 build_caption_text, export_images,
                                 is_in_place, list_existing_names,
                                 plan_export_names, plan_text_file_writes,
                                 unique_name, write_text_files)
from models.image_storage import write_caption_file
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
    image = _image(tmp_path / 'src' / 'cat.jpg', tags=['t'])
    planned, overrides = plan_export_names([image], destination)
    assert planned[0][1].name == 'cat.jpg'
    # The image file is overridden (the user confirms replacing it).
    assert overrides == ['cat.jpg']


def test_plan_renames_instead_of_overwriting_a_caption(tmp_path):
    # Accepted behavior change (M3): a pre-existing `cat.txt` in the
    # destination used to be listed in the overrides and silently replaced
    # by the exported image's caption. The caption is now never
    # overwritten: the image is renamed instead (like
    # `move_images_to_folder`).
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'cat.jpg').write_bytes(b'old')
    (destination / 'cat.txt').write_bytes(b'old')
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    image = _image(source, tags=['t'])
    planned, overrides = plan_export_names([image], destination)
    assert planned[0][1].name == 'cat_1.jpg'
    assert overrides == []
    # The pre-existing caption stays untouched after the export.
    result = export_images([image], ', ', destination)
    assert result.failed == []
    assert (destination / 'cat.txt').read_bytes() == b'old'
    assert (destination / 'cat_1.txt').is_file()


def test_plan_override_check_is_case_insensitive(tmp_path):
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'Cat.jpg').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg')
    _planned, overrides = plan_export_names([image], destination)
    assert overrides == ['cat.jpg']


def test_plan_avoids_a_preexisting_caption_even_without_text_files(tmp_path):
    # Regression (m9): with `write_text_files` off, an exported `cat.jpg`
    # would sit next to the destination's foreign `cat.txt` and silently
    # adopt it on the next load in text-file mode. The stem is forbidden
    # regardless of the flag, so the image is renamed instead — and no
    # override warning is raised for a text file.
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'cat.txt').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg')
    planned, overrides = plan_export_names(
        [image], destination, write_text_files=False)
    assert planned[0][1].name == 'cat_1.jpg'
    assert overrides == []


def test_plan_avoids_a_preexisting_caption_for_an_untagged_image(tmp_path):
    # Regression (n5): an untagged image writes no caption file, so the old
    # plan warned (in `overrides`) about a `cat.txt` overwrite that never
    # happens. The rename is the only outcome; no warning either way.
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'cat.txt').write_bytes(b'old')
    image = _image(tmp_path / 'src' / 'cat.jpg')
    planned, overrides = plan_export_names([image], destination)
    assert planned[0][1].name == 'cat_1.jpg'
    assert overrides == []


def test_plan_same_stem_different_extension_gets_distinct_captions(tmp_path):
    # Regression (M3): two same-stem images with different extensions and
    # source folders used to keep both names and both write `cat.txt`, the
    # second silently overwriting the first (last-writer-wins). The second
    # must be renamed so every caption lands on its own file.
    first_source = make_image(tmp_path / 'a' / 'cat.jpg')
    second_source = make_image(tmp_path / 'b' / 'cat.png')
    first = _image(first_source, tags=['a tags'])
    second = _image(second_source, tags=['b tags'])
    planned, overrides = plan_export_names(
        [first, second], tmp_path / 'out')
    stems = [path.stem for _image, path in planned]
    assert stems == ['cat', 'cat_1']
    assert overrides == []
    # And the export really writes two distinct caption files.
    destination = tmp_path / 'out'
    result = export_images([first, second], ', ', destination)
    assert result.failed == []
    assert len(set(result.written_text_files)) == 2
    assert 'a tags' in (destination / 'cat.txt').read_text()
    assert 'b tags' in (destination / 'cat_1.txt').read_text()


def test_plan_image_already_in_destination_is_not_an_override(tmp_path):
    image = _image(tmp_path / 'out' / 'cat.jpg')
    planned, overrides = plan_export_names([image], tmp_path / 'out')
    assert planned[0][1] == tmp_path / 'out' / 'cat.jpg'
    assert overrides == []


def test_plan_in_place_image_with_own_caption_keeps_its_name(tmp_path):
    # Regression (R1): the caption-stem restriction (which keeps images
    # away from caption files they would silently adopt) must not apply to
    # an in-place image's OWN caption file — the rename it caused would
    # break the in-place detection (computed after the rename) and
    # duplicate the image in its own folder.
    source = make_image(tmp_path / 'out' / 'cat.jpg')
    (tmp_path / 'out' / 'cat.txt').write_text('own tags\n\n')
    image = _image(source, tags=['own tags'])
    planned, overrides = plan_export_names([image], tmp_path / 'out')
    assert planned[0][1] == tmp_path / 'out' / 'cat.jpg'
    assert overrides == []


def test_plan_in_place_image_still_forbids_its_stem_to_the_batch(tmp_path):
    # The in-place exemption is for the image's own name only: the stem it
    # claims for its caption write still forbids the rest of the batch.
    in_place_source = make_image(tmp_path / 'out' / 'cat.jpg')
    (tmp_path / 'out' / 'cat.txt').write_text('own tags\n\n')
    foreign_source = make_image(tmp_path / 'b' / 'cat.png')
    in_place = _image(in_place_source, tags=['own tags'])
    foreign = _image(foreign_source, tags=['foreign tags'])
    planned, overrides = plan_export_names(
        [in_place, foreign], tmp_path / 'out')
    stems = [path.stem for _, path in planned]
    assert stems == ['cat', 'cat_1']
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


def test_export_symlink_of_a_vanished_source_is_a_failure(tmp_path):
    # Regression (m8): a source that vanished between the load and the
    # export was exported as a DANGLING SYMLINK and reported as success —
    # a non-strict `resolve()` succeeds for a missing path, and `symlink_to`
    # happily links to the missing target (unlike copy and hard link, whose
    # syscalls fail on a missing source). A vanished source must land in
    # `result.failed`.
    source = make_image(tmp_path / 'gone.png')
    source.unlink()
    image = _image(source, tags=['t'], description='d')
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK)
    assert len(result.failed) == 1
    assert result.failed[0][0].path == source
    assert 'no longer exists' in result.failed[0][1]
    assert not result.exported_images
    link = tmp_path / 'out' / 'gone.png'
    assert not link.exists() and not link.is_symlink()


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
    assert result.movable_sources == []


def test_export_image_in_the_destination_folder_keeps_its_file(tmp_path):
    # The export folder is the source folder: the image file is not
    # copied onto itself, but the caption file is (re)written.
    source = make_image(tmp_path / 'out' / 'cat.jpg', random=False)
    image = _image(source, tags=['t'])
    result = export_images([image], ', ', tmp_path / 'out')
    assert result.failed == []
    assert result.exported_images == [tmp_path / 'out' / 'cat.jpg']
    assert (tmp_path / 'out' / 'cat.txt').read_text() == 't\n\n'


def test_export_in_place_with_own_caption_writes_nothing(tmp_path):
    # Regression (R1): exporting an image into its own folder where its own
    # caption file already exists is a no-op for the image file (the base
    # behavior). The caption-stem restriction renamed it to `cat_1.jpg`
    # instead, and the export DUPLICATED it there with a fresh `cat_1.txt`
    # and no override warning (in move mode the source was then trashed).
    source = make_image(tmp_path / 'out' / 'cat.jpg', random=False)
    original = source.read_bytes()
    caption = tmp_path / 'out' / 'cat.txt'
    caption.write_text('own tags\n\n')
    image = _image(source, tags=['own tags'])
    result = export_images([image], ', ', tmp_path / 'out')
    assert result.failed == []
    assert result.exported_images == [tmp_path / 'out' / 'cat.jpg']
    assert {path.name for path in (tmp_path / 'out').iterdir()} == {
        'cat.jpg', 'cat.txt'}
    assert source.read_bytes() == original
    assert caption.read_text() == 'own tags\n\n'


# --- move (symlink fallback) ---------------------------------------------------------

def test_export_symlink_move_regular_file_is_a_real_copy(tmp_path):
    # A move deletes the source afterwards, and a symlink cannot own the
    # data: a regular source must be exported as a real copy, not a link
    # that would dangle.
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    image = _image(source, tags=['t'])
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK, move=True)
    destination = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert not destination.is_symlink()
    assert destination.is_file()
    assert destination.read_bytes() == source.read_bytes()


def test_export_symlink_move_symlink_source_stays_a_link(tmp_path):
    # A source that is itself a symlink is exported as a link: only the
    # link is removed by the move, its target (the data) is untouched.
    target = make_image(tmp_path / 'real' / 'cat.jpg', random=False)
    source = tmp_path / 'src' / 'cat.jpg'
    source.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, source)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK, move=True)
    link = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert link.is_symlink()
    assert link.resolve() == target.resolve()
    assert target.is_file()


def test_export_symlink_without_move_regular_file_is_a_link(tmp_path):
    # Control: without a move a symlink export links the (regular) source,
    # as before.
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK)
    link = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert link.is_symlink()
    assert link.resolve() == source.resolve()


def test_export_copy_move_is_a_real_copy(tmp_path):
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.COPY, move=True)
    destination = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert not destination.is_symlink()
    assert destination.read_bytes() == source.read_bytes()


def test_export_hardlink_move_shares_the_inode(tmp_path):
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    image = _image(source)
    result = export_images([image], ', ', tmp_path / 'out',
                           mode=ExportMode.HARDLINK, move=True)
    destination = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert os.stat(destination).st_ino == os.stat(source).st_ino


def test_export_hardlink_move_symlink_source_links_the_target(tmp_path):
    # A symlink source is hard linked *through* its target: the destination
    # is a hard link of the data file (not a second name for the link, as
    # `link(2)` would create on Linux), and the source link — not the
    # target — is what the move removes.
    target = make_image(tmp_path / 'real' / 'cat.jpg', random=False)
    source = tmp_path / 'src' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    os.symlink(target, source)
    result = export_images([_image(source)], ', ', tmp_path / 'out',
                           mode=ExportMode.HARDLINK, move=True)
    destination = tmp_path / 'out' / 'cat.jpg'
    assert result.failed == []
    assert not destination.is_symlink()
    assert destination.is_file()
    assert os.stat(destination).st_ino == os.stat(target).st_ino
    assert os.lstat(destination).st_ino != os.lstat(source).st_ino
    assert result.movable_sources == [source]
    # The target (the data) is untouched.
    assert target.is_file()


def test_export_hardlink_move_a_dangling_symlink_fails(tmp_path):
    # A dangling symlink has no data to link: the image fails, and a failed
    # export keeps its original (it is never listed as movable).
    source = tmp_path / 'src' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    os.symlink(tmp_path / 'src' / 'missing.jpg', source)
    result = export_images([_image(source)], ', ', tmp_path / 'out',
                           mode=ExportMode.HARDLINK, move=True)
    assert len(result.failed) == 1
    assert result.failed[0][0].path == source
    assert result.exported_images == []
    assert result.movable_sources == []
    assert source.is_symlink()


# --- is_in_place ---------------------------------------------------------------------

def test_is_in_place_with_the_same_spelling(tmp_path):
    source = tmp_path / 'a' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    assert is_in_place(source, source)
    assert is_in_place(source, tmp_path / 'a' / '.' / 'cat.jpg')


def test_is_in_place_through_a_directory_alias(tmp_path):
    # The same file reached through a symlinked directory is the same
    # location (the source must not be "moved" onto itself).
    source = tmp_path / 'data' / 'images' / 'a.png'
    source.parent.mkdir(parents=True)
    source.write_bytes(b'x')
    (tmp_path / 'link').symlink_to(
        tmp_path / 'data', target_is_directory=True)
    assert is_in_place(source, tmp_path / 'link' / 'images' / 'a.png')


def test_is_in_place_a_distinct_link_to_the_same_file_is_not_in_place(tmp_path):
    # A separate directory entry that points at the same target (for
    # example a previous symlink export into the output folder) is *not*
    # the source's own location: the export replaces it, and the source can
    # be removed.
    target = tmp_path / 'real' / 'cat.png'
    target.parent.mkdir(parents=True)
    target.write_bytes(b'x')
    source = tmp_path / 'images' / 'cat.png'
    source.parent.mkdir(parents=True)
    os.symlink(target, source)
    other = tmp_path / 'out' / 'cat.png'
    other.parent.mkdir(parents=True)
    os.symlink(target, other)
    assert not is_in_place(source, other)


def test_is_in_place_a_missing_destination_is_not_in_place(tmp_path):
    source = tmp_path / 'a' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    assert not is_in_place(source, tmp_path / 'out' / 'cat.jpg')


# --- movable_sources (the sources a move export may delete) -------------------------

def test_movable_sources_lists_only_the_exported(tmp_path):
    good = make_image(tmp_path / 'a' / 'good.jpg', random=False)
    bad = make_image(tmp_path / 'b' / 'bad.jpg', random=False)
    destination = tmp_path / 'out'
    destination.mkdir()
    (destination / 'bad.jpg').mkdir()  # a directory blocks 'bad.jpg'
    result = export_images(
        [_image(good, tags=['x']), _image(bad, tags=['y'])],
        ', ', destination, move=True)
    # Only `good` was exported (its destination was created); `bad` failed.
    assert result.movable_sources == [good]


def test_movable_sources_excludes_an_in_place_image(tmp_path):
    # An image whose folder is the output folder is exported in place and
    # must never be removed: it is the only copy.
    in_place = make_image(tmp_path / 'out' / 'cat.jpg', random=False)
    other = make_image(tmp_path / 'src' / 'other.jpg', random=False)
    result = export_images(
        [_image(in_place, tags=['t']), _image(other, tags=['t'])],
        ', ', tmp_path / 'out', move=True)
    assert result.movable_sources == [other]


def test_movable_sources_excludes_an_in_place_image_reached_through_an_alias(
        tmp_path):
    # The output folder is the source folder seen through a symlinked
    # directory: the destination is the source's own file, so it must never
    # be removed (it is the only copy).
    source = make_image(tmp_path / 'data' / 'images' / 'a.png', random=False)
    (tmp_path / 'link').symlink_to(
        tmp_path / 'data', target_is_directory=True)
    result = export_images([_image(source)], ', ',
                           tmp_path / 'link' / 'images', move=True)
    assert result.failed == []
    assert result.exported_images == [tmp_path / 'link' / 'images' / 'a.png']
    assert result.movable_sources == []
    # The export wrote nothing: the file is untouched.
    assert source.is_file()


def test_movable_sources_a_symlink_source_is_movable(tmp_path):
    # The destination is a separate link to the source's target: removing
    # the source link leaves the destination (and the data) intact.
    target = make_image(tmp_path / 'real' / 'cat.jpg', random=False)
    source = tmp_path / 'src' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    os.symlink(target, source)
    result = export_images([_image(source)], ', ', tmp_path / 'out',
                           mode=ExportMode.SYMLINK, move=True)
    assert result.movable_sources == [source]


def test_movable_sources_a_hardlink_destination_is_movable(tmp_path):
    # The destination is a new *name* for the source's inode: removing the
    # source's name keeps the data reachable through the destination.
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    result = export_images([_image(source)], ', ', tmp_path / 'out',
                           mode=ExportMode.HARDLINK, move=True)
    assert result.movable_sources == [source]


def test_movable_sources_a_preexisting_link_is_replaced_and_movable(tmp_path):
    # Re-exporting into an output folder that already holds a link to the
    # same target: the existing entry is replaced (and listed as an
    # override), so the source is moved.
    target = make_image(tmp_path / 'real' / 'cat.jpg', random=False)
    source = tmp_path / 'src' / 'cat.jpg'
    source.parent.mkdir(parents=True)
    os.symlink(target, source)
    output = tmp_path / 'out'
    output.mkdir()
    os.symlink(target, output / 'cat.jpg')
    image = _image(source)
    _planned, overrides = plan_export_names([image], output)
    assert overrides == ['cat.jpg']
    result = export_images([image], ', ', output,
                           mode=ExportMode.SYMLINK, move=True)
    assert result.movable_sources == [source]
    link = output / 'cat.jpg'
    assert link.is_symlink()
    assert link.resolve() == target.resolve()


def test_movable_sources_empty_when_move_is_off(tmp_path):
    source = make_image(tmp_path / 'src' / 'cat.jpg', random=False)
    result = export_images([_image(source)], ', ', tmp_path / 'out')
    assert result.movable_sources == []


# --- build_caption_text -------------------------------------------------------------

def test_build_caption_text_both_is_the_standard_format(tmp_path):
    # The standard caption format: pinned to the spec bytes AND tied to a
    # real `write_caption_file` write, so a format change on either side
    # fails this test.
    caption_path = write_caption_file(tmp_path / 'cat.jpg', ['cat', 'dog'],
                                      'a cat', ', ')
    written = caption_path.read_text()
    assert build_caption_text(['cat', 'dog'], 'a cat',
                              CaptionContent.TAGS_AND_DESCRIPTION, ', ') \
        == written
    assert written == 'cat, dog\n\na cat'


def test_build_caption_text_writes_a_single_part():
    assert build_caption_text(['cat', 'dog'], 'a cat',
                              CaptionContent.TAGS_ONLY, ', ') == 'cat, dog'
    assert build_caption_text(['cat', 'dog'], 'a cat',
                              CaptionContent.DESCRIPTION_ONLY, ', ') \
        == 'a cat'


def test_build_caption_text_accepts_a_content_string():
    # The enum value is the display text, so a stored setting round-trips.
    assert build_caption_text(['cat'], '', CaptionContent.TAGS_ONLY, ', ') \
        == build_caption_text(['cat'], '', 'Tags only', ', ')


# --- plan_text_file_writes -----------------------------------------------------------

def test_plan_text_files_targets_the_images_own_folder(tmp_path):
    image = _image(tmp_path / 'cat.jpg', tags=['cat'], description='a cat')
    planned, existing = plan_text_file_writes(
        [image], CaptionContent.TAGS_AND_DESCRIPTION, ', ')
    assert len(planned) == 1
    assert planned[0][0] is image
    assert planned[0][1] == tmp_path / 'cat.txt'
    assert planned[0][2] == 'cat\n\na cat'
    assert existing == []


def test_plan_text_files_skips_the_empty_content(tmp_path):
    # Both: skipped only when both parts are empty.
    described_only = _image(tmp_path / 'a.jpg', description='desc')
    tagged_only = _image(tmp_path / 'b.jpg', tags=['t'])
    empty = _image(tmp_path / 'c.jpg')
    planned, _existing = plan_text_file_writes(
        [described_only, tagged_only, empty],
        CaptionContent.TAGS_AND_DESCRIPTION, ', ')
    assert [image.path for image, _path, _text in planned] == [
        tmp_path / 'a.jpg', tmp_path / 'b.jpg']
    # Tags only: an untagged image is skipped even with a description.
    planned, _existing = plan_text_file_writes(
        [described_only, tagged_only], CaptionContent.TAGS_ONLY, ', ')
    assert [image.path for image, _path, _text in planned] == [
        tmp_path / 'b.jpg']
    # Description only: the other way around.
    planned, _existing = plan_text_file_writes(
        [described_only, tagged_only],
        CaptionContent.DESCRIPTION_ONLY, ', ')
    assert [image.path for image, _path, _text in planned] == [
        tmp_path / 'a.jpg']


def test_plan_text_files_lists_existing_targets(tmp_path):
    # A caption file already next to the image: the overwrite is listed
    # (the dialog confirms it before writing).
    (tmp_path / 'cat.txt').write_text('old')
    image = _image(tmp_path / 'cat.jpg', tags=['cat'])
    _planned, existing = plan_text_file_writes(
        [image], CaptionContent.TAGS_ONLY, ', ')
    assert existing == [str(tmp_path / 'cat.txt')]


def test_plan_text_files_an_empty_selection_plans_nothing(tmp_path):
    image = _image(tmp_path / 'cat.jpg')
    planned, existing = plan_text_file_writes(
        [image], CaptionContent.TAGS_AND_DESCRIPTION, ', ')
    assert planned == []
    assert existing == []


# --- write_text_files ----------------------------------------------------------------

def test_write_text_files_writes_the_planned_files(tmp_path):
    first = _image(tmp_path / 'a.jpg', tags=['a'])
    second = _image(tmp_path / 'b.jpg', description='b desc')
    planned, _existing = plan_text_file_writes(
        [first, second], CaptionContent.TAGS_AND_DESCRIPTION, ', ')
    result = write_text_files(planned)
    assert result.failed == []
    assert result.written == [tmp_path / 'a.txt', tmp_path / 'b.txt']
    assert (tmp_path / 'a.txt').read_text() == 'a\n\n'
    assert (tmp_path / 'b.txt').read_text() == '\n\nb desc'


def test_write_text_files_replaces_an_existing_file(tmp_path):
    (tmp_path / 'a.txt').write_text('old content')
    image = _image(tmp_path / 'a.jpg', tags=['a'])
    planned, existing = plan_text_file_writes(
        [image], CaptionContent.TAGS_ONLY, ', ')
    assert existing == [str(tmp_path / 'a.txt')]  # detected ...
    result = write_text_files(planned)
    assert result.failed == []
    assert (tmp_path / 'a.txt').read_text() == 'a'


def test_write_text_files_a_directory_target_is_a_failure(tmp_path):
    (tmp_path / 'bad.txt').mkdir()  # a directory in the way
    good = _image(tmp_path / 'good.jpg', tags=['g'])
    bad = _image(tmp_path / 'bad.jpg', tags=['b'])
    planned, _existing = plan_text_file_writes(
        [good, bad], CaptionContent.TAGS_ONLY, ', ')
    result = write_text_files(planned)
    assert len(result.failed) == 1
    assert result.failed[0][0].path == bad.path
    # The other image is written normally.
    assert tmp_path / 'good.txt' in result.written


def test_write_text_files_same_stem_targets_collide(tmp_path):
    # `a.png` and `a.jpg` in the same folder plan the same `a.txt`.
    first = _image(tmp_path / 'a.png', tags=['a'])
    second = _image(tmp_path / 'a.jpg', tags=['b'])
    planned, _existing = plan_text_file_writes(
        [first, second], CaptionContent.TAGS_ONLY, ', ')
    assert [target for _image, target, _text in planned] == [
        tmp_path / 'a.txt', tmp_path / 'a.txt']
    result = write_text_files(planned)
    # Neither is written (no arbitrary winner); both are reported.
    assert result.written == []
    assert len(result.failed) == 2
    assert 'same .txt file' in result.failed[0][1]
    assert not (tmp_path / 'a.txt').exists()


def test_plan_text_files_lists_a_colliding_target_once(tmp_path):
    (tmp_path / 'a.txt').write_text('old')
    first = _image(tmp_path / 'a.png', tags=['a'])
    second = _image(tmp_path / 'a.jpg', tags=['b'])
    _planned, existing = plan_text_file_writes(
        [first, second], CaptionContent.TAGS_ONLY, ', ')
    assert existing == [str(tmp_path / 'a.txt')]
