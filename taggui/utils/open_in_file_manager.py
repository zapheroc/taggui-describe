"""
Opening a file in the system's file manager, with the file itself selected.

The image list's 'Open In Folder' action uses it, so the user can jump from an
image in TagGUI to its place on disk. No platform offers one uniform way to ask
for that:

- **Windows**: `explorer /select,"<path>"`. The quote must sit *after* the
  comma — that is where Explorer's own parser expects it — so the command is
  built as a string rather than an argument list (Python would wrap the whole
  argument in quotes, putting the quote before `/select`). Explorer also exits
  with 1 even when it succeeded, so its exit status means nothing here.
- **macOS**: `open -R <path>` reveals the file in Finder.
- **Linux**: there is no standard, so the desktop environment decides which
  file manager to ask, and only some of them can select a file: `nautilus
  --select`, `dolphin --select` and `nemo --select` take the file to select as
  an argument, while `thunar` selects a file URI on its own. Everything else —
  an unknown desktop environment, or a manager that is not installed — is asked
  to open the *folder* through `xdg-open` instead: a degradation, not an error.

Every command is fire-and-forget (`Popen`, never waited for): the file manager
keeps running after the command returns, and the GUI must not block on it.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

# `XDG_CURRENT_DESKTOP` values (colon-separated, e.g. `ubuntu:GNOME`) mapped to
# the file manager that can open a folder with a given file selected, plus the
# arguments that make it select the file. Compared case-insensitively; empty
# arguments mean the manager selects a file URI on its own (Thunar).
#
# Verified against the managers' own documentation: nautilus documents
# `-s, --select`, dolphin documents `--select`, and Thunar documents that a file
# URI is "selected in new file manager windows". Nemo's man page does not list
# `--select` (it is a Nautilus fork and claims to support the other standard
# GNOME options), so that one mapping is inherited rather than verified.
_DESKTOP_FILE_MANAGERS = (
    (('GNOME', 'GNOME_CLASSIC', 'UNITY', 'UBUNTU', 'POP'), 'nautilus',
     ('--select',)),
    (('KDE', 'PLASMA'), 'dolphin', ('--select',)),
    (('CINNAMON', 'X_CINNAMON'), 'nemo', ('--select',)),
    (('XFCE', 'X_FCE'), 'thunar', ()),
)


def build_open_in_file_manager_command(path: Path) -> list[str] | str:
    """
    The command that shows `path` in the system's file manager, in the form
    `subprocess.Popen` takes: a list of arguments on macOS and Linux, a command
    string on Windows (see the module docstring for the quoting).
    """
    if sys.platform == 'win32':
        return f'explorer /select,"{path}"'
    if sys.platform == 'darwin':
        return ['open', '-R', str(path)]
    return _linux_command(path)


def _linux_command(path: Path) -> list[str]:
    """
    The Linux command: the desktop environment's file manager asked to open the
    folder with `path` selected, or the folder itself through `xdg-open` when
    the desktop environment is unknown or its file manager is not installed.
    """
    desktop = [token.strip().upper() for token
               in os.environ.get('XDG_CURRENT_DESKTOP', '').split(':')]
    for desktop_tokens, executable, arguments in _DESKTOP_FILE_MANAGERS:
        if (any(token in desktop_tokens for token in desktop)
                and shutil.which(executable)):
            return [executable, *arguments, str(path)]
    return ['xdg-open', str(path.parent)]


def _reveal_target(path: Path) -> Path:
    """
    What to show: `path` itself while it is still on disk, else its folder. A
    file that disappeared outside the app (deleted or moved while it was
    loaded) would otherwise make Explorer open its own default folder instead of
    the place the image lives in.
    """
    if path.exists():
        return path
    parent = path.parent
    return parent if parent.is_dir() else path


def open_in_file_manager(path: Path) -> bool:
    """
    Show `path` — or its folder, when the file is gone — in the system's file
    manager. Returns whether a command was launched (it is not: there may be no
    file manager to launch, e.g. no `xdg-open` and no desktop session).
    """
    command = build_open_in_file_manager_command(_reveal_target(path))
    try:
        subprocess.Popen(command)
    except OSError:
        return False
    return True
