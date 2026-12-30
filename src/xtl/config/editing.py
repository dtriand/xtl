"""
Change an ``xtl.toml`` without ever leaving an invalid or half-written one behind: whoever edits it works on its text,
and only a valid text replaces the file. How the text is edited, *e.g.* in a form or in another program, isn't decided
here.
"""

import difflib
import os
from pathlib import Path
import shutil
import tempfile

import tomlkit

from xtl.config.files import free_backup_path
from xtl.config.settings import XTLSettings
from xtl.config.version import version as current_version


class ConfigChangedError(OSError):
    """
    A config file isn't what it was when it was opened.
    """


class ConfigFile:
    """
    An ``xtl.toml`` that is being edited.
    """

    def __init__(self, path: Path):
        """
        :param path: The file. If it is a link, its target is edited.
        :raises OSError: If it can't be read.
        :raises ValueError: If it isn't text in UTF-8.
        """
        self.path = path.resolve()
        self._contents = self.path.read_bytes()
        self.text = self._contents.decode('utf-8')
        """What is in the file, with its own line endings"""

    @staticmethod
    def upgrade(text: str) -> str:
        """
        The text for the current version of XTL, if it is from an older one, with its comments. Otherwise the same text,
        also if it can't be upgraded because it has errors.

        :param text: The text of a config file.
        """
        try:
            version = XTLSettings._get_version(tomlkit.parse(text).unwrap())
            if version is None or version.tuple_safe >= current_version.tuple_safe:
                return text
            return XTLSettings.upgrade_toml(text)
        except ValueError:
            return text

    @staticmethod
    def check(text: str) -> tuple[list[str], list[str]]:
        """
        The errors in a text, with which :meth:`save` refuses it, and the warnings.

        :param text: The text of a config file.
        """
        return XTLSettings.check_text(text)

    def diff(self, text: str) -> list[str]:
        """
        What another text changes in the file, as the lines of a unified diff without line endings. Empty if nothing.

        :param text: The other text.
        """
        lines = difflib.unified_diff(
            self.text.splitlines(), text.splitlines(), f'{self.path} (now)', f'{self.path} (edited)', lineterm=''
        )
        return list(lines)

    def check_writable(self) -> None:
        """
        Find out before the editing whether :meth:`save` can work.

        :raises PermissionError: If the file or its directory can't be written to.
        """
        for path in (self.path, self.path.parent):
            if not os.access(path, os.W_OK):
                raise PermissionError(f'No permission to write to {path}')

    def save(self, text: str) -> Path:
        """
        Replace the file, in one step, and keep a backup of it.

        :param text: The new text.
        :return: The backup.
        :raises ValueError: If the text isn't a valid config file.
        :raises ConfigChangedError: If the file was changed or deleted since it was read.
        :raises OSError: If it can't be written. The file is then as it was.
        """
        errors, _ = self.check(text)
        if errors:
            raise ValueError('; '.join(errors))

        # In the same directory, since only there it can replace the file in one step
        fd, name = tempfile.mkstemp(prefix=f'{self.path.name}.', suffix='.tmp', dir=self.path.parent)
        new = Path(name)
        try:
            contents = text.encode('utf-8')
            with os.fdopen(fd, 'wb') as f:
                f.write(contents)
            try:
                is_changed = self.path.read_bytes() != self._contents
            except FileNotFoundError:
                is_changed = True
            if is_changed:
                raise ConfigChangedError(f'The file was changed by something else in the meantime: {self.path}')
            shutil.copymode(self.path, new)
            backup = free_backup_path(self.path)
            shutil.copy2(self.path, backup)
            try:
                os.replace(new, self.path)
            except OSError:
                backup.unlink()
                raise
        finally:
            new.unlink(missing_ok=True)
        self._contents, self.text = contents, text
        return backup
