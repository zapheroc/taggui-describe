"""
`models/image_storage.py`: the pluggable storage layer.

- `compute_content_hash` (xxh3-128, chunked reads)
- the two backends: `TextFileStorage` (.txt caption files; the D1 rule —
  never create `images`/`tags`/`image_tags` rows) and `SqliteStorage`
  (one record per content hash)
- the batched `hash_cache` (buffer, flush, hit, miss, prune)
- the record helpers: `clear_database`, `import_images`,
  `get_database_tag_names`, `export_images_to_text_files`,
  `migrate_database`, `get_image_storage`
- the Find Duplicates tables: `phash` (mirror merge semantics),
  `ignored_similarity_groups`, `similarity_kept_images`
- schema migrations (fresh, legacy v2, the v4-with-pairs table)
"""
import os
import sqlite3
from pathlib import Path

import pytest

import models.image_storage as image_storage
from models.image_storage import (SqliteStorage, TextFileStorage,
                                  clear_database, clear_group_ignores,
                                  clear_similarity_cache,
                                  clear_similarity_kept,
                                  compute_content_hash,
                                  export_images_to_text_files,
                                  flush_phash_cache, get_database_tag_names,
                                  get_image_storage,
                                  load_ignored_groups, load_phashes,
                                  load_similarity_kept, buffer_phash_row,
                                  import_images, migrate_database,
                                  read_caption_file, remove_ignored_group,
                                  remove_similarity_kept,
                                  store_ignored_group, update_similarity_kept,
                                  write_caption_file)
from models.similarity import PHASH_VERSION
from utils.image import Image

from tests.helpers import make_duplicate, make_image


def _image(path: Path, tags=None, description='', content_hash=None) -> Image:
    return Image(path=path, dimensions=None, tags=list(tags or []),
                 description=description, content_hash=content_hash)


def _db_rows(db_path: Path, table: str) -> list:
    connection = sqlite3.connect(db_path)
    try:
        return connection.execute(f'SELECT * FROM {table}').fetchall()
    finally:
        connection.close()


# --- compute_content_hash -------------------------------------------------------

def test_compute_content_hash_is_stable_and_128_bit(tmp_path):
    path = tmp_path / 'a.bin'
    path.write_bytes(b'hello world')
    digest = compute_content_hash(path)
    assert digest == compute_content_hash(path)
    assert len(digest) == 32  # 128 bits, hex
    int(digest, 16)  # valid hex


def test_compute_content_hash_depends_only_on_the_content(tmp_path):
    first = tmp_path / 'a.bin'
    second = tmp_path / 'sub' / 'b.bin'
    second.parent.mkdir()
    first.write_bytes(b'same content')
    second.write_bytes(b'same content')
    assert compute_content_hash(first) == compute_content_hash(second)
    second.write_bytes(b'different content')
    assert compute_content_hash(first) != compute_content_hash(second)


def test_compute_content_hash_missing_file_raises(tmp_path):
    with pytest.raises(OSError):
        compute_content_hash(tmp_path / 'missing.bin')


def test_compute_content_hash_large_file_matches_single_pass(tmp_path):
    # A file spanning several HASH_CHUNK_SIZE reads must hash identically
    # to a single-pass hash of the whole content.
    import xxhash

    data = os.urandom(3 * image_storage.HASH_CHUNK_SIZE + 12345)
    path = tmp_path / 'large.bin'
    path.write_bytes(data)
    assert compute_content_hash(path) == xxhash.xxh3_128(data).hexdigest()


# --- backend selection -------------------------------------------------------------

def test_get_image_storage_defaults_to_sqlite(isolated_env):
    storage = get_image_storage()
    assert isinstance(storage, SqliteStorage)
    assert storage.db_path == isolated_env
    assert storage.tag_separator == ', '
    assert SqliteStorage.shared_content_records is True
    assert TextFileStorage.shared_content_records is False


def test_get_image_storage_text_backend(settings, isolated_env):
    settings.setValue('storage_backend', 'text')
    settings.sync()
    storage = get_image_storage()
    assert isinstance(storage, TextFileStorage)
    assert storage.db_path == isolated_env
    assert storage.tag_separator == ', '


# --- SqliteStorage -----------------------------------------------------------------

def test_sqlite_round_trip(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')

    tags, description, content_hash = storage.load_image(image_path)
    assert tags == []
    assert description == ''
    assert content_hash == compute_content_hash(image_path)

    storage.save_image(_image(image_path, tags=['cat', 'dog'],
                              description='a cat',
                              content_hash=content_hash))
    assert storage.load_image(image_path) == (
        ['cat', 'dog'], 'a cat', content_hash)


def test_sqlite_save_computes_the_hash_when_missing(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.save_image(_image(image_path, tags=['x']))  # no content_hash
    assert storage.load_image(image_path) == (
        ['x'], '', compute_content_hash(image_path))


def test_sqlite_duplicate_content_shares_one_record(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    first = make_image(tmp_path / 'a.png')
    second = make_duplicate(first, tmp_path / 'b.png')

    storage.save_image(_image(first, tags=['shared'], description='s'))
    # The byte-identical copy reads the same record.
    assert storage.load_image(second) == (
        ['shared'], 's', compute_content_hash(first))
    # And saving through the second copy updates the shared record.
    storage.save_image(_image(second, tags=['updated']))
    assert storage.load_image(first)[0] == ['updated']


def test_sqlite_load_imports_the_caption_file_additively(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    write_caption_file(image_path, ['from caption'], 'caption text', ', ')

    tags, description, content_hash = storage.load_image(image_path)
    assert tags == ['from caption']
    assert description == 'caption text'

    # The record now exists: changing the caption file does NOT overwrite
    # it (the import is additive only).
    write_caption_file(image_path, ['changed'], 'other', ', ')
    assert storage.load_image(image_path) == (
        ['from caption'], 'caption text', content_hash)
    rows = _db_rows(tmp_path / 'db.sqlite3', 'images')
    assert len(rows) == 1


def test_sqlite_load_without_a_caption_file_creates_no_record(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.load_image(image_path)
    assert _db_rows(tmp_path / 'db.sqlite3', 'images') == []


def test_sqlite_load_of_a_deleted_file_degrades(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    image_path.unlink()
    assert storage.load_image(image_path) == ([], '', None)


def test_sqlite_tags_are_never_deleted(tmp_path):
    # Old tag names stay in the `tags` table: every tag ever stored remains
    # available as a suggestion.
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    content_hash = compute_content_hash(image_path)
    storage.save_image(_image(image_path, tags=['a', 'b'],
                              content_hash=content_hash))
    storage.save_image(_image(image_path, tags=['c'],
                              content_hash=content_hash))
    assert get_database_tag_names(tmp_path / 'db.sqlite3') == ['a', 'b', 'c']
    # And the image's own tags are replaced, in order.
    assert storage.load_image(image_path)[0] == ['c']


def test_sqlite_tag_order_is_preserved(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ',')
    image_path = make_image(tmp_path / 'a.png')
    storage.save_image(_image(image_path, tags=['zeta', 'alpha', 'mid']))
    assert storage.load_image(image_path)[0] == ['zeta', 'alpha', 'mid']


def test_sqlite_save_images_batches(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    first = make_image(tmp_path / 'a.png')
    second = make_image(tmp_path / 'b.png')
    failed = storage.save_images([
        _image(first, tags=['t1']),
        _image(second, tags=['t2']),
    ])
    assert failed == []
    assert storage.load_image(first)[0] == ['t1']
    assert storage.load_image(second)[0] == ['t2']


def test_sqlite_save_images_empty_list(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    assert storage.save_images([]) == []


def test_sqlite_save_images_collects_unhashable_images(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    good = make_image(tmp_path / 'a.png')
    missing = tmp_path / 'does-not-exist.png'
    failed = storage.save_images([
        _image(missing, tags=['x']),
        _image(good, tags=['y']),
    ])
    assert failed == [_image(missing, tags=['x'])]
    # The other image is saved normally.
    assert storage.load_image(good)[0] == ['y']


def test_sqlite_save_images_rolls_back_the_whole_batch(tmp_path):
    storage = SqliteStorage(tmp_path / 'db.sqlite3', ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.save_image(_image(image_path, tags=['original']))

    # A trigger that aborts every DELETE makes the batch's
    # `DELETE FROM image_tags` fail mid-transaction: the whole batch must
    # roll back (the earlier image is untouched), and every input image is
    # reported as failed.
    connection = sqlite3.connect(tmp_path / 'db.sqlite3')
    connection.execute(
        'CREATE TRIGGER abort_deletes BEFORE DELETE ON image_tags '
        'BEGIN SELECT RAISE(ABORT, \'disk full\'); END')
    connection.commit()
    connection.close()

    failed = storage.save_images([
        _image(image_path, tags=['new']),
        _image(make_image(tmp_path / 'b.png'), tags=['other']),
    ])
    assert len(failed) == 2
    # The pre-existing record survived the rolled-back batch.
    assert storage.load_image(image_path)[0] == ['original']


# --- the hash_cache -------------------------------------------------------------------

def test_hash_cache_is_buffered_then_flushed(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    content_hash = storage.load_image(image_path)[2]

    # The row is buffered, not committed, by the load itself.
    assert len(image_storage._hash_cache_pending) == 1
    assert _db_rows(db_path, 'hash_cache') == []
    storage.flush_hash_cache()
    assert image_storage._hash_cache_pending == []

    (path, size, mtime_ns, ctime_ns, inode, stored_hash,) = \
        _db_rows(db_path, 'hash_cache')[0]
    stat = image_path.stat()
    assert path == str(image_path)
    assert stored_hash == content_hash
    assert (size, mtime_ns, ctime_ns, inode) == (
        stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)


def test_hash_cache_hit_avoids_rehashing(tmp_path, monkeypatch):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    first_hash = storage.load_image(image_path)[2]
    storage.flush_hash_cache()

    calls = {'count': 0}
    real_hash = image_storage.compute_content_hash

    def counting_hash(path):
        calls['count'] += 1
        return real_hash(path)

    monkeypatch.setattr(image_storage, 'compute_content_hash', counting_hash)
    second_hash = storage.load_image(image_path)[2]
    assert second_hash == first_hash
    assert calls['count'] == 0  # served from the cache


def test_hash_cache_miss_on_changed_file(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    first_hash = storage.load_image(image_path)[2]
    storage.flush_hash_cache()

    image_path.write_bytes(os.urandom(256))
    second_hash = storage.load_image(image_path)[2]
    assert second_hash != first_hash
    assert second_hash == compute_content_hash(image_path)
    storage.flush_hash_cache()
    # The row is replaced, not duplicated.
    assert len(_db_rows(db_path, 'hash_cache')) == 1


def test_hash_cache_prune(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.load_image(image_path)
    storage.flush_hash_cache()
    assert len(_db_rows(db_path, 'hash_cache')) == 1

    storage.prune_hash_cache([image_path])
    assert _db_rows(db_path, 'hash_cache') == []


def test_hash_cache_flush_survives_an_unavailable_database(tmp_path):
    # A database that cannot be opened (here: corrupted after the load)
    # must not fail the load's completion flush: the failure is reported,
    # the rows stay queued, and a later healthy flush drains them.
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.load_image(image_path)
    assert len(image_storage._hash_cache_pending) == 1

    db_path.write_bytes(b'THIS IS NOT A SQLITE DATABASE FILE ' * 64)
    storage.flush_hash_cache()
    # The rows stay queued for a later flush (nothing was lost).
    assert len(image_storage._hash_cache_pending) == 1

    healthy_path = tmp_path / 'healthy.sqlite3'
    SqliteStorage(healthy_path, ', ').flush_hash_cache()
    assert image_storage._hash_cache_pending == []
    assert len(_db_rows(healthy_path, 'hash_cache')) == 1


def test_hash_cache_prune_survives_an_unavailable_database(tmp_path):
    # The same for the refresh's prune step: stale rows are harmless, so a
    # database that cannot be opened is reported, never raised — a refresh
    # must not fail over derived cache data.
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.load_image(image_path)
    storage.flush_hash_cache()
    assert len(_db_rows(db_path, 'hash_cache')) == 1

    db_path.write_bytes(b'THIS IS NOT A SQLITE DATABASE FILE ' * 64)
    storage.prune_hash_cache([image_path])


# --- TextFileStorage --------------------------------------------------------------------

def test_text_storage_loads_the_caption_and_resolves_the_hash(isolated_env,
                                                              tmp_path):
    storage = TextFileStorage(', ', isolated_env)
    image_path = make_image(tmp_path / 'a.png')
    write_caption_file(image_path, ['tagged'], 'a description', ', ')

    tags, description, content_hash = storage.load_image(image_path)
    assert tags == ['tagged']
    assert description == 'a description'
    assert content_hash == compute_content_hash(image_path)

    # D1: text-file mode must never create record rows — only the derived
    # `hash_cache` row.
    storage.flush_hash_cache()
    assert _db_rows(isolated_env, 'images') == []
    assert _db_rows(isolated_env, 'tags') == []
    assert _db_rows(isolated_env, 'image_tags') == []
    assert len(_db_rows(isolated_env, 'hash_cache')) == 1


def test_text_storage_save_writes_the_caption_file(tmp_path):
    storage = TextFileStorage(', ', tmp_path / 'db.sqlite3')
    image_path = make_image(tmp_path / 'a.png')
    storage.save_image(_image(image_path, tags=['x', 'y'], description='d'))
    assert read_caption_file(image_path, ', ') == (['x', 'y'], 'd')


def test_text_storage_without_a_caption_file(tmp_path):
    storage = TextFileStorage(', ', tmp_path / 'db.sqlite3')
    image_path = make_image(tmp_path / 'a.png')
    tags, description, content_hash = storage.load_image(image_path)
    assert tags == []
    assert description == ''
    assert content_hash == compute_content_hash(image_path)


def test_text_storage_with_an_unavailable_database_degrades(tmp_path):
    # The database location is unusable (its parent is a file): the image
    # still loads, with its caption data and no content hash.
    blocker = tmp_path / 'blocker'
    blocker.write_bytes(b'not a directory')
    storage = TextFileStorage(', ', blocker / 'sub' / 'db.sqlite3')
    image_path = make_image(tmp_path / 'a.png')
    write_caption_file(image_path, ['tagged'], 'd', ', ')
    tags, description, content_hash = storage.load_image(image_path)
    assert tags == ['tagged']
    assert description == 'd'
    assert content_hash is None


# --- the record helpers ---------------------------------------------------------------------

def test_clear_database_keeps_the_schema_and_hash_cache(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.load_image(image_path)
    storage.flush_hash_cache()
    storage.save_image(_image(image_path, tags=['t']))

    assert clear_database(db_path) == 1
    assert _db_rows(db_path, 'images') == []
    assert _db_rows(db_path, 'tags') == []
    assert _db_rows(db_path, 'image_tags') == []
    # The derived hash cache survives: the file's content did not change.
    assert len(_db_rows(db_path, 'hash_cache')) == 1
    # The database is still usable.
    assert storage.load_image(image_path) == (
        [], '', compute_content_hash(image_path))


def test_clear_database_empty(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    image_storage._connect(db_path).close()
    assert clear_database(db_path) == 0


def test_import_images_overwrites_records(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ', ')
    image_path = make_image(tmp_path / 'a.png')
    storage.save_image(_image(image_path, tags=['old'], description='o'))

    import_images([_image(image_path, tags=['new'], description='n')],
                  db_path)
    assert storage.load_image(image_path) == (
        ['new'], 'n', compute_content_hash(image_path))


def test_get_database_tag_names_is_alphabetical(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    storage = SqliteStorage(db_path, ',')
    first = make_image(tmp_path / 'a.png')
    second = make_image(tmp_path / 'b.png')
    storage.save_images([
        _image(first, tags=['banana', 'apple']),
        _image(second, tags=['cherry']),
    ])
    assert get_database_tag_names(db_path) == ['apple', 'banana', 'cherry']


def test_export_images_to_text_files(tmp_path):
    first = make_image(tmp_path / 'a.png')
    second = make_image(tmp_path / 'b.png')
    failed = export_images_to_text_files(
        [_image(first, tags=['t'], description='d'),
         _image(second, tags=['x'])],
        ', ')
    assert failed == []
    assert (tmp_path / 'a.txt').read_text(encoding='utf-8') == 't\n\nd'
    assert (tmp_path / 'b.txt').read_text(encoding='utf-8') == 'x\n\n'


def test_export_images_to_text_files_collects_failures(tmp_path):
    blocker = tmp_path / 'blocker'
    blocker.write_bytes(b'not a directory')
    failed = export_images_to_text_files(
        [_image(blocker / 'sub' / 'a.png', tags=['t'])], ', ')
    assert failed == [blocker / 'sub' / 'a.png']


def test_migrate_database_moves_the_file(tmp_path):
    old_path = tmp_path / 'old' / 'db.sqlite3'
    image_storage._connect(old_path).close()
    new_path = tmp_path / 'new' / 'db.sqlite3'

    migrate_database(old_path, new_path)

    assert not old_path.exists()
    assert new_path.exists()
    assert get_database_tag_names(new_path) == []  # usable at the new place


def test_migrate_database_keeps_the_original_when_unverifiable(tmp_path,
                                                               monkeypatch):
    old_path = tmp_path / 'old' / 'db.sqlite3'
    image_storage._connect(old_path).close()
    new_path = tmp_path / 'new' / 'db.sqlite3'

    # A copy whose bytes do not match the original.
    monkeypatch.setattr(
        image_storage, 'compute_content_hash',
        lambda path: 'f' * 32 if path == old_path else 'e' * 32)
    with pytest.raises(OSError):
        migrate_database(old_path, new_path)
    # The original survived, and the bad copy was removed.
    assert old_path.exists()
    assert not new_path.exists()


# --- the Find Duplicates tables ------------------------------------------------------------------

def test_phash_round_trip_and_mirror_merge(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    h1 = 'a' * 32
    h2 = 'b' * 32

    buffer_phash_row(db_path, h1, '1' * 64, PHASH_VERSION, None)
    buffer_phash_row(db_path, h2, '2' * 64, PHASH_VERSION, '3' * 64)
    flush_phash_cache(db_path)
    assert load_phashes(db_path) == {
        h1: ('1' * 64, None, PHASH_VERSION),
        h2: ('2' * 64, '3' * 64, PHASH_VERSION),
    }

    # A row written without a mirror never wipes a stored one (same
    # version: COALESCE keeps the old mirror).
    buffer_phash_row(db_path, h2, '4' * 64, PHASH_VERSION, None)
    flush_phash_cache(db_path)
    assert load_phashes(db_path)[h2] == ('4' * 64, '3' * 64, PHASH_VERSION)

    # A version bump (a hash algorithm change) replaces the stored mirror —
    # it was computed by the old algorithm.
    buffer_phash_row(db_path, h2, '5' * 64, PHASH_VERSION + 1, None)
    flush_phash_cache(db_path)
    assert load_phashes(db_path)[h2] == ('5' * 64, None, PHASH_VERSION + 1)


def test_clear_similarity_cache_keeps_the_ignores(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    buffer_phash_row(db_path, 'a' * 32, '1' * 64, PHASH_VERSION, None)
    flush_phash_cache(db_path)
    store_ignored_group(db_path, 'exact:a' * 32, 'a' * 32, 'Duplicates', '')

    assert clear_similarity_cache(db_path) == 1
    assert load_phashes(db_path) == {}
    assert len(load_ignored_groups(db_path)) == 1


def test_ignored_groups_round_trip(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    assert load_ignored_groups(db_path) == []

    store_ignored_group(db_path, 'phash:6:seed1', 'seed1',
                        'Near Duplicates', '6')
    store_ignored_group(db_path, 'exact:content1', 'content1',
                        'Duplicates', '')
    # Re-storing the same key replaces the row (no duplicate).
    store_ignored_group(db_path, 'exact:content1', 'content1',
                        'Duplicates', '')
    groups = load_ignored_groups(db_path)
    assert len(groups) == 2
    assert ('phash:6:seed1', 'seed1', 'Near Duplicates', '6') in groups

    remove_ignored_group(db_path, 'phash:6:seed1')
    assert load_ignored_groups(db_path) == [
        ('exact:content1', 'content1', 'Duplicates', '')]
    # Removing an unknown group is a no-op.
    remove_ignored_group(db_path, 'phash:6:seed1')

    assert clear_group_ignores(db_path) == 1
    assert load_ignored_groups(db_path) == []
    assert clear_group_ignores(db_path) == 0


def test_similarity_kept_round_trip(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    h_keep = 'k' * 32
    h_unkeep = 'u' * 32
    h_default = 'd' * 32

    assert load_similarity_kept(db_path) == {}
    update_similarity_kept(db_path,
                           {h_keep: 1, h_unkeep: 0},
                           removals=[h_default])
    # Returning to the default state deletes the row.
    update_similarity_kept(db_path, {}, removals=[h_keep])
    assert load_similarity_kept(db_path) == {h_unkeep: 0}

    assert remove_similarity_kept(db_path,
                                  [h_unkeep, h_default, None]) == 1
    assert load_similarity_kept(db_path) == {}
    assert remove_similarity_kept(db_path, []) == 0
    assert remove_similarity_kept(db_path, [None]) == 0


def test_clear_similarity_kept(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    update_similarity_kept(db_path, {'a' * 32: 1, 'b' * 32: 0},
                           removals=['c' * 32])
    buffer_phash_row(db_path, 'a' * 32, '1' * 64, PHASH_VERSION, None)
    flush_phash_cache(db_path)
    store_ignored_group(db_path, 'exact:a' * 32, 'a' * 32, 'Duplicates', '')

    assert clear_similarity_kept(db_path) == 2
    assert load_similarity_kept(db_path) == {}
    # The pHash cache and the ignored groups are kept.
    assert len(load_phashes(db_path)) == 1
    assert len(load_ignored_groups(db_path)) == 1
    # An empty table clears nothing.
    assert clear_similarity_kept(db_path) == 0


# --- schema migrations -----------------------------------------------------------------------

def test_fresh_database_reaches_the_current_version(tmp_path):
    db_path = tmp_path / 'db.sqlite3'
    connection = image_storage._connect(db_path)
    try:
        version = connection.execute(
            'PRAGMA user_version').fetchone()[0]
        assert version == image_storage.SCHEMA_VERSION
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert {'images', 'tags', 'image_tags', 'hash_cache', 'phash',
                'ignored_similarity_groups',
                'similarity_kept_images'} <= tables
    finally:
        connection.close()


def test_legacy_version_2_database_migrates(tmp_path):
    # A database from the earlier build: `user_version` 2 with a
    # `path_index` table and no `hash_cache`. The (deliberately empty)
    # version-2 step must advance it past the hash-cache creation.
    db_path = tmp_path / 'db.sqlite3'
    connection = sqlite3.connect(db_path)
    connection.execute('CREATE TABLE path_index (path TEXT PRIMARY KEY)')
    connection.execute('PRAGMA user_version = 2')
    connection.commit()
    connection.close()

    connection = image_storage._connect(db_path)
    try:
        version = connection.execute(
            'PRAGMA user_version').fetchone()[0]
        assert version == image_storage.SCHEMA_VERSION
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert 'hash_cache' in tables
        assert 'path_index' in tables  # left in place for rollback safety
    finally:
        connection.close()


def test_version_4_with_pairs_table_drops_the_pairs(tmp_path):
    # A database from the earlier version-4 build: it is at
    # `user_version` 4 and has the `ignored_similarity_pairs` table, which
    # the current version-5 step drops again.
    db_path = tmp_path / 'db.sqlite3'
    connection = sqlite3.connect(db_path)
    connection.execute(
        'CREATE TABLE ignored_similarity_pairs (a TEXT, b TEXT)')
    connection.execute('PRAGMA user_version = 4')
    connection.commit()
    connection.close()

    connection = image_storage._connect(db_path)  # migrates 4 -> 5 -> 6
    try:
        assert connection.execute(
            'PRAGMA user_version').fetchone()[0] == image_storage.SCHEMA_VERSION
        tables = {row[0] for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert 'ignored_similarity_pairs' not in tables
        assert 'similarity_kept_images' in tables
    finally:
        connection.close()


def test_concurrent_first_connections_do_not_fail(tmp_path):
    # The first connections of a directory load race on the DDL; with
    # IF NOT EXISTS every connection succeeds.
    db_path = tmp_path / 'db.sqlite3'
    connections = [image_storage._connect(db_path) for _ in range(4)]
    for connection in connections:
        assert connection.execute(
            'PRAGMA user_version').fetchone()[0] == \
            image_storage.SCHEMA_VERSION
        connection.close()
