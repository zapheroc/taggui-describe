import os
import shutil
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from models.image_storage import (build_caption_file_text,
                                  write_caption_file)
from utils.image import Image


class ExportMode(str, Enum):
    COPY = 'Copy'
    SYMLINK = 'Symlink'
    HARDLINK = 'Hard link'


@dataclass
class ExportResult:
    # The destination paths of the image files that were exported.
    exported_images: list[Path] = field(default_factory=list)
    # The caption files that were written.
    written_text_files: list[Path] = field(default_factory=list)
    # The images that had no tags and no description, so no caption file
    # was written for them.
    skipped_text_files: int = 0
    # The (image, error message) pairs for the images that failed to export.
    failed: list[tuple[Image, str]] = field(default_factory=list)
    # For a `move=True` export: the source image files it is now safe to
    # delete — the successfully exported ones whose destination entry this
    # export created or replaced. An image exported in place (the output
    # folder is its own folder) is never listed: deleting it would remove
    # the only copy. Empty unless `move` was true.
    movable_sources: list[Path] = field(default_factory=list)


def unique_name(base_name: str, used_names: set[str],
                forbidden_stems: set[str] = frozenset()) -> str:
    """
    `base_name` if it is not used, otherwise the first of
    `stem_1.suffix`, `stem_2.suffix`, ... that is not used.

    `used_names` contains casefolded names: `Cat.jpg` and `cat.jpg` collide
    because on case-insensitive file systems (Windows, macOS) they would
    overwrite each other.

    `forbidden_stems` contains casefolded stems that no candidate (including
    `base_name` itself) may use, whatever its number: `move_images_to_folder`
    passes the stems of the caption files already in the destination, so a
    renamed image is never placed next to a caption file it would silently
    adopt (or that its own caption write would land on top of).
    """
    stem, suffix = os.path.splitext(base_name)
    number = 0
    while True:
        candidate_stem = stem if number == 0 else f'{stem}_{number}'
        candidate = f'{candidate_stem}{suffix}'
        if (candidate.casefold() not in used_names
                and candidate_stem.casefold() not in forbidden_stems):
            return candidate
        number += 1


def list_existing_names(destination: Path) -> set[str]:
    """The casefolded names of the files already in `destination`.

    An empty set is returned when the folder does not exist yet (or is not a
    directory): nothing can be overwritten. Other errors (for example a
    permission error) are deliberately not caught: silently skipping the
    check would let a later operation overwrite files without confirmation.
    """
    try:
        return {path.name.casefold() for path in destination.iterdir()}
    except (FileNotFoundError, NotADirectoryError):
        return set()


def plan_export_names(images: list[Image], destination: Path,
                      write_text_files: bool = True
                      ) -> tuple[list[tuple[Image, Path]], list[str]]:
    """
    Plan where each image will be exported to in the flat `destination`
    folder. Images whose file names collide are renamed (`cat.jpg`,
    `cat_1.jpg`, ...) so that no two exports share a name.

    Returns a list of (image, destination image path) pairs in input order,
    and the names of the IMAGE files already in `destination` that the plan
    will overwrite. Caption files are never overwritten: an image is never
    planned under a stem whose caption file is already in `destination` (or
    claimed by an earlier image of this batch), so it is renamed instead
    (consistent with `move_images_to_folder`'s never-overwrite). The one
    exception is an image exported in place (the destination is its own
    folder): it keeps its name — the caption in the destination is its own,
    and a rename would break the in-place detection (which compares the
    source with the destination spelled under the planned name) and
    duplicate the image in its own folder.

    Renaming only happens when two images in the export set collide, or
    when an image would be placed next to a caption file it would silently
    adopt: an exported image that matches a file already in `destination`
    keeps its name (it is listed in the overrides, and the user confirms
    replacing it). Name comparisons are case-insensitive so that `Cat.jpg`
    and `cat.jpg` do not collide on case-insensitive file systems.
    """
    existing_names = list_existing_names(destination)
    # Stems (casefolded, like `existing_names`) of the caption files already
    # in `destination`: no image may be planned under one of them, whatever
    # its number — its caption file would sit next to the existing one and,
    # in text-file mode, the image would silently adopt the foreign caption
    # (this applies even with `write_text_files` off).
    existing_caption_stems = {os.path.splitext(name)[0]
                              for name in existing_names
                              if name.endswith('.txt')}
    # Stems (casefolded) of the caption files the images of this batch will
    # write to `destination`: the caption file follows the image's stem, so
    # two same-stem images (different extension or source folder) would
    # target the same file, the second silently overwriting the first.
    used_caption_stems: set[str] = set()
    used_names = set()
    planned = []
    overrides = []
    for image in images:
        # An image in its own folder is exported in place (nothing is
        # copied) and keeps its name: the caption in the destination is its
        # own (its claim below still protects the rest of the batch), and
        # the in-place check below must compare the source with the
        # destination spelled under the image's real name — a rename would
        # break it and duplicate the image in its own folder.
        if (image.path.name.casefold() not in used_names
                and is_in_place(image.path, destination / image.path.name)):
            name = image.path.name
        else:
            # Only `used_names` (the batch) restricts the name itself: an
            # image whose name matches a file already in `destination` keeps
            # it and is listed in the overrides (the user confirms replacing
            # it). The caption stems restrict the STEM, whatever the number.
            name = unique_name(image.path.name, used_names,
                               existing_caption_stems | used_caption_stems)
        used_names.add(name.casefold())
        destination_path = destination / name
        same_location = is_in_place(image.path, destination_path)
        if not same_location and name.casefold() in existing_names:
            overrides.append(name)
        if write_text_files and (image.tags or image.description):
            # Exactly the condition the export loop writes a caption file
            # for: such an image claims its stem so no other image of this
            # batch can target the same caption file. In-place images claim
            # too (their caption write lands on the destination stem). The
            # Image objects are not mutated between plan and export (the
            # dialog is modal).
            used_caption_stems.add(destination_path.stem.casefold())
        planned.append((image, destination_path))
    return planned, overrides


def _export_image_file(source: Path, destination: Path,
                       mode: ExportMode, move: bool = False) -> bool:
    """Copy, symlink, or hard link `source` to `destination`.

    Returns whether the destination entry was created or replaced — in that
    case `source` can be deleted without losing the data (see
    `export_images` with `move=True`). An image exported in place (the
    destination is its own file) returns False: nothing was done.

    When `move` is true the caller is going to delete `source` right after
    this returns, so the destination must be able to stand on its own:
    a symlink to `source` would dangle. A source that is itself a symlink is
    exported as a link in symlink mode (only the link is deleted; its target
    — which holds the data — is untouched), and in hard link mode it is
    linked through its target: the destination is a hard link of the target
    file, and a dangling symlink fails (there is no data to link).
    """
    if is_in_place(source, destination):
        # The image is already at the destination (the export folder is the
        # source folder, even reached through a symlinked folder alias);
        # copying it onto itself would fail.
        return False
    if destination.is_dir():
        # `shutil.copy` would silently copy into a directory that has the
        # same name instead of failing; reject it explicitly so that the
        # image is reported as failed.
        raise OSError(f'{destination} is a directory; expected a file')
    if destination.exists() or destination.is_symlink():
        # Replace an existing file (the user confirmed the override). A
        # symlink or hard link cannot be created over an existing path, so
        # the old file is removed first; `shutil.copy` would replace it
        # either way.
        destination.unlink()
    if mode == ExportMode.COPY:
        shutil.copy(source, destination)
    elif mode == ExportMode.SYMLINK:
        if move and not source.is_symlink():
            # The caller is about to delete `source`, and a symlink cannot
            # own the data: exporting a link would leave a dangling one.
            # Export a real copy instead so the move is clean.
            shutil.copy(source, destination)
        else:
            # A non-strict `resolve()` succeeds for a vanished path too, and
            # `symlink_to` would then create a dangling link and report
            # success (unlike copy and hard link, whose syscalls fail on a
            # missing source): reject a vanished source explicitly so it is
            # reported as failed. `exists()` follows symlinks, so a dangling
            # symlink source is rejected too (linking to its missing target
            # would be broken).
            if not source.exists():
                raise FileNotFoundError(f'{source} no longer exists')
            # Always write an absolute link so the link works regardless of
            # where the export folder (or the source) is later moved.
            destination.symlink_to(source.resolve())
    elif mode == ExportMode.HARDLINK:
        # Link the target, not the link: `link(2)` follows a symlink on some
        # platforms (Windows) but hard links the link *itself* on others
        # (Linux) — resolving first links the data on every platform, and a
        # dangling symlink fails here (there is no data to link) instead of
        # exporting a broken link.
        os.link(source.resolve(), destination)
    else:
        raise ValueError(f'Unknown export mode: {mode!r}')
    return True


def is_in_place(source: Path, destination: Path) -> bool:
    """
    Whether `destination` is `source`'s own file location — the same
    directory entry, spelled the same way or reached through a
    differently-spelled path (e.g. the output folder is the source folder
    seen through a symlinked directory). Exporting in place writes nothing
    (the image is the only copy) and its source must never be removed.

    Two checks, because neither alone is sufficient:
    - the same spelling (a normalized absolute path) is the same name;
    - `lstat` (which does not follow the final symlink) has the same
      (device, inode): the same directory entry reached through a different
      spelling, or a hard link of the source that existed before the export
      — treated as in place as well (conservative: the source is left
      alone).
    A *separate* link to the same file — for example a previous symlink
    export into the output folder — has its own (device, inode) and is *not*
    in place: the export replaces the destination there, and the source can
    be removed. A destination that does not (yet) exist is not in place.
    """
    if (os.path.normcase(os.path.abspath(str(source)))
            == os.path.normcase(os.path.abspath(str(destination)))):
        return True
    try:
        source_stat = os.lstat(source)
        destination_stat = os.lstat(destination)
    except OSError:
        return False
    return ((source_stat.st_dev, source_stat.st_ino)
            == (destination_stat.st_dev, destination_stat.st_ino))


def export_images(images: list[Image], tag_separator: str, destination: Path,
                  mode: ExportMode | str = ExportMode.COPY,
                  write_text_files: bool = True,
                  move: bool = False) -> ExportResult:
    """
    Export the given images (in input order) to the flat `destination`
    folder: each image is copied, symlinked, or hard linked according to
    `mode`, and — when `write_text_files` is true — an image with tags or a
    description gets a caption file written next to its exported copy, in
    the standard format.

    When `move` is true the caller intends to delete each source afterwards,
    so a symlink export of a regular file becomes a real copy (a symlink
    cannot own the data and would dangle once the source is gone). Which
    sources a move may delete is reported in `result.movable_sources`: the
    successfully exported images whose destination this export created or
    replaced. An image exported in place is never listed (it is the only
    copy), and a failed export keeps its source. Deleting the sources is the
    caller's responsibility and must use a recoverable delete.

    The destination folder is created if it does not exist; a failure to
    create it raises `OSError`. Failures on individual images do not stop
    the export: they are recorded in the returned result.
    """
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except OSError as exception:
        raise OSError(f'Failed to create the output folder '
                      f'{destination}: {exception}') from exception
    mode = ExportMode(mode)
    planned, _ = plan_export_names(images, destination, write_text_files)
    result = ExportResult()
    for image, destination_path in planned:
        try:
            created = _export_image_file(image.path, destination_path,
                                         mode, move)
            if write_text_files:
                if image.tags or image.description:
                    text_file_path = write_caption_file(
                        destination_path, image.tags, image.description,
                        tag_separator)
                    result.written_text_files.append(text_file_path)
                else:
                    result.skipped_text_files += 1
            # Only an image whose image file *and* caption file (if it has
            # tags or a description) were written counts as exported.
            result.exported_images.append(destination_path)
            # The source can be deleted only because this export created or
            # replaced the destination entry: a failed export and an image
            # exported in place are never listed.
            if move and created:
                result.movable_sources.append(image.path)
        except OSError as exception:
            result.failed.append((image, str(exception)))
    return result


# --- Write Text Files (the caption export for image-model training) --------------


class CaptionContent(str, Enum):
    """
    Which parts of an image's caption the text-file export writes. The
    values are the combo box's display texts (like `ExportMode`'s and
    `Scope`'s), so a stored setting is the enum value directly.
    """
    TAGS_AND_DESCRIPTION = 'Tags and description'
    TAGS_ONLY = 'Tags only'
    DESCRIPTION_ONLY = 'Description only'


@dataclass
class TextFileExportResult:
    # The text files that were written.
    written: list[Path] = field(default_factory=list)
    # The (image, error message) pairs for the images that failed to write.
    failed: list[tuple[Image, str]] = field(default_factory=list)


def build_caption_text(tags: list[str], description: str,
                       content: CaptionContent | str,
                       tag_separator: str) -> str:
    """
    The text one image's caption file gets for the given content choice.

    `TAGS_AND_DESCRIPTION` is the standard caption format — the tags joined
    by the tag separator, a blank line, the description: built by the same
    `build_caption_file_text` `write_caption_file` uses, so the two writers
    cannot drift apart. The other choices write a single part.
    """
    content = CaptionContent(content)
    if content == CaptionContent.TAGS_AND_DESCRIPTION:
        return build_caption_file_text(tags, description, tag_separator)
    if content == CaptionContent.TAGS_ONLY:
        return tag_separator.join(tags)
    return description


def plan_text_file_writes(images: list[Image], content: CaptionContent | str,
                          tag_separator: str
                          ) -> tuple[list[tuple[Image, Path, str]], list[str]]:
    """
    Plan the text file each image gets written to — `<stem>.txt` next to
    the image itself (the training layout: the caption file beside the
    image file) — with its text for the given content choice.

    Images whose selected content is empty are skipped (no file is written
    for them, and whatever exists at their target is not touched): both —
    no tags and no description (the same condition `export_images` skips
    on); tags only — no tags; description only — no description.

    Returns a list of (image, target path, text) triples in input order,
    and the paths of the text files that already exist at the planned
    targets — the overwrites the caller confirms before writing (each path
    listed once, even when two images of the same file stem plan the same
    target). Existing targets are detected with the platform's own
    `exists()`, so on case-insensitive file systems (Windows, macOS) a
    differently-cased name is caught there too.
    """
    content = CaptionContent(content)
    planned = []
    existing = []
    existing_set = set()
    for image in images:
        tags, description = image.tags, image.description
        if content == CaptionContent.TAGS_AND_DESCRIPTION:
            if not tags and not description:
                continue
        elif content == CaptionContent.TAGS_ONLY:
            if not tags:
                continue
        elif not description:
            continue
        target = image.path.with_suffix('.txt')
        if target.exists():
            # Listed once even when two images of the same file stem plan
            # the same target (`write_text_files` refuses that collision).
            path_text = str(target)
            if path_text not in existing_set:
                existing_set.add(path_text)
                existing.append(path_text)
        planned.append((image, target,
                        build_caption_text(tags, description, content,
                                           tag_separator)))
    return planned, existing


def write_text_files(planned: list[tuple[Image, Path, str]]
                     ) -> TextFileExportResult:
    """
    Write each planned text file, replacing whatever is already at its
    target (the caller confirmed the overwrites). The files are written
    with the same encoding the caption files use (`utf-8`, undecodable
    characters replaced). Failures on individual images do not stop the
    rest: they are recorded in the returned result.

    Two images in the same folder with the same file stem (`a.png` and
    `a.jpg`) plan the same `.txt` target — writing both in order would
    silently lose the first one's caption. Every image of a colliding
    target is recorded as a failure and none of them is written (no
    arbitrary winner), so the summary reports the collision for the user
    to resolve in the dataset.
    """
    result = TextFileExportResult()
    target_counts = {}
    for _image, target, _text in planned:
        target_counts[target] = target_counts.get(target, 0) + 1
    for image, target, text in planned:
        if target_counts[target] > 1:
            result.failed.append(
                (image, 'another image in the same folder exports to the '
                        'same .txt file, so neither was written'))
            continue
        try:
            target.write_text(text, encoding='utf-8', errors='replace')
        except OSError as exception:
            result.failed.append((image, str(exception)))
        else:
            result.written.append(target)
    return result
