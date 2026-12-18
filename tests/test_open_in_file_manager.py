"""
`utils/open_in_file_manager.py`: the 'Open In Folder' command — built per
platform and launched. No file manager is ever started here: `Popen` is
stubbed, so the tests only assert the command that would be launched.
"""

import sys

import utils.open_in_file_manager as open_module
from utils.open_in_file_manager import (build_open_in_file_manager_command,
                                        open_in_file_manager)


def _stub_linux_desktop(monkeypatch, desktop: str | None, which=None):
    """Patch the module to a Linux run with the given `XDG_CURRENT_DESKTOP`
    value (removed when `None`) and a `shutil.which` that reports the given
    managers as installed (the default: all of them)."""
    monkeypatch.setattr(sys, 'platform', 'linux')
    if desktop is None:
        monkeypatch.delenv('XDG_CURRENT_DESKTOP', raising=False)
    else:
        monkeypatch.setenv('XDG_CURRENT_DESKTOP', desktop)
    monkeypatch.setattr(open_module.shutil, 'which',
                        which or (lambda name: f'/usr/bin/{name}'))


def test_windows_command_quotes_after_the_comma(tmp_path, monkeypatch):
    # Explorer's own parser expects the quote *after* the comma, so the command
    # is a string: an argument list would quote the whole argument instead and
    # put the quote before `/select`.
    monkeypatch.setattr(sys, 'platform', 'win32')
    path = tmp_path / 'a.png'
    assert (build_open_in_file_manager_command(path)
            == f'explorer /select,"{path}"')


def test_macos_command_reveals_in_finder(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'platform', 'darwin')
    path = tmp_path / 'a.png'
    assert (build_open_in_file_manager_command(path)
            == ['open', '-R', str(path)])


def test_gnome_asks_nautilus_to_select_the_file(tmp_path, monkeypatch):
    _stub_linux_desktop(monkeypatch, 'ubuntu:GNOME')
    path = tmp_path / 'a.png'
    assert (build_open_in_file_manager_command(path)
            == ['nautilus', '--select', str(path)])


def test_kde_asks_dolphin_to_select_the_file(tmp_path, monkeypatch):
    _stub_linux_desktop(monkeypatch, 'KDE')
    path = tmp_path / 'a.png'
    assert (build_open_in_file_manager_command(path)
            == ['dolphin', '--select', str(path)])


def test_xfce_asks_thunar_without_a_flag(tmp_path, monkeypatch):
    # Thunar selects a file URI on its own (its man page), so it gets no flag.
    _stub_linux_desktop(monkeypatch, 'XFCE')
    path = tmp_path / 'a.png'
    assert build_open_in_file_manager_command(path) == ['thunar', str(path)]


def test_cinnamon_asks_nemo_to_select_the_file(tmp_path, monkeypatch):
    _stub_linux_desktop(monkeypatch, 'CINNAMON')
    path = tmp_path / 'a.png'
    assert (build_open_in_file_manager_command(path)
            == ['nemo', '--select', str(path)])


def test_an_unknown_desktop_opens_the_folder(tmp_path, monkeypatch):
    # No `XDG_CURRENT_DESKTOP` (e.g. started from a bare terminal): the folder
    # is opened through `xdg-open`, without a selection.
    _stub_linux_desktop(monkeypatch, None)
    path = tmp_path / 'images' / 'a.png'
    assert build_open_in_file_manager_command(path) == [
        'xdg-open', str(tmp_path / 'images')]


def test_a_manager_that_is_not_installed_falls_back_to_xdg_open(
        tmp_path, monkeypatch):
    _stub_linux_desktop(monkeypatch, 'GNOME', which=lambda name: None)
    path = tmp_path / 'a.png'
    assert build_open_in_file_manager_command(path) == [
        'xdg-open', str(tmp_path)]


def test_open_in_file_manager_launches_the_command(tmp_path, monkeypatch):
    _stub_linux_desktop(monkeypatch, 'KDE')
    commands = []
    monkeypatch.setattr(open_module.subprocess, 'Popen',
                        lambda command: commands.append(command))
    path = tmp_path / 'a.png'
    path.write_bytes(b'not really a png')
    assert open_in_file_manager(path) is True
    assert commands == [['dolphin', '--select', str(path)]]


def test_a_file_that_is_gone_is_shown_by_its_folder(tmp_path, monkeypatch):
    # Deleted or moved outside the app while it was still loaded: showing the
    # folder beats letting Explorer open its own default folder instead.
    _stub_linux_desktop(monkeypatch, 'KDE')
    commands = []
    monkeypatch.setattr(open_module.subprocess, 'Popen',
                        lambda command: commands.append(command))
    gone = tmp_path / 'gone.png'
    assert open_in_file_manager(gone) is True
    assert commands == [['dolphin', '--select', str(tmp_path)]]


def test_a_failed_launch_is_reported_as_false(tmp_path, monkeypatch):
    # No file manager to launch (no `xdg-open`, no desktop session): the action
    # does nothing instead of raising.
    _stub_linux_desktop(monkeypatch, None)

    def fail(command):
        raise FileNotFoundError(command)

    monkeypatch.setattr(open_module.subprocess, 'Popen', fail)
    path = tmp_path / 'a.png'
    path.write_bytes(b'not really a png')
    assert open_in_file_manager(path) is False
