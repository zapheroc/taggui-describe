"""
Prove the fixture layer works: isolated settings, an isolated database
location, and a live (offscreen) Qt application.
"""
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QSettings

from utils.image import Image
from utils.settings import DEFAULT_SETTINGS, get_settings, get_tag_separator


def test_qapplication_is_live(qapp):
    assert QCoreApplication.instance() is qapp


def test_settings_start_from_defaults(settings):
    settings.setValue('tag_separator', 'SOMETHING')
    settings.sync()
    assert get_settings().value('tag_separator', type=str) == 'SOMETHING'


def test_settings_ini_is_redirected():
    # The suite must never touch the developer's real settings file: the
    # QSettings INI resolves under the session temp `XDG_CONFIG_HOME`
    # (see `_qsettings_path` in conftest — `QSettings.setPath` is a silent
    # no-op in the installed PySide6, so the env var is the mechanism).
    import os
    settings = QSettings('taggui', 'taggui')
    assert settings.fileName().startswith(os.environ['XDG_CONFIG_HOME'])


def test_settings_default_tag_separator():
    # `insert_space_after_tag_separator` defaults to True.
    assert get_tag_separator() == ', '
    assert DEFAULT_SETTINGS['storage_backend'] == 'sqlite'


def test_database_path_is_isolated(isolated_env, tmp_path):
    from models.image_storage import get_database_path

    assert get_database_path() == isolated_env
    assert not get_database_path().exists()  # created on first use, not before


def test_explicit_database_path_setting_wins(settings, tmp_path):
    from models.image_storage import get_database_path

    explicit = tmp_path / 'somewhere' / 'my-db.sqlite3'
    settings.setValue('database_path', str(explicit))
    assert get_database_path() == explicit


def test_image_dataclass_defaults():
    image = Image(path=Path('/tmp/a.png'), dimensions=None)
    assert image.tags == []
    assert image.description == ''
    assert image.thumbnail is None
    assert image.content_hash is None
    assert image.duplicate_count == 0
    assert image.duplicate_position == 0
