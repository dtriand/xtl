"""
A program to edit a TOML file in a form. The file is only written once the model finds nothing wrong with it.
"""

from pathlib import Path
from typing import ClassVar, Protocol

from rich.cells import cell_len
from rich.text import Text
from textual import on
from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.widgets import Footer, Static
from textual.widgets._footer import FooterKey

from xtl.tui.apps import QuestionScreen, TerminalApp
from xtl.tui.diffs import style_diff
from xtl.tui.forms.document import OptionsDocument
from xtl.tui.forms.form import OptionsForm
from xtl_core.utils.strings import count_noun


class EditedFile(Protocol):
    """
    What the form needs from a file, *e.g.* a :class:`~xtl.config.editing.ConfigFile`.
    """

    path: Path
    text: str
    """What is in the file"""

    def diff(self, text: str) -> list[str]:
        """
        What another text changes, as the lines of a unified diff.
        """
        ...

    def check(self, text: str) -> tuple[list[str], list[str]]:
        """
        The errors in another text, with which it can't be saved, and the warnings.
        """
        ...

    def save(self, text: str) -> Path:
        """
        Replace what is in the file, and return the backup of it.

        :raises OSError: If it can't be written.
        """
        ...


class _ModelFooter(Footer):
    """
    The keys, and on the right the model that validates the document, if there is space for both.
    """

    DEFAULT_CSS = """
    _ModelFooter > .model { dock: right; width: auto; padding: 0 1; color: ansi_cyan; }
    _ModelFooter.-narrow > .model { display: none; }
    """

    def __init__(self, model_name: str):
        super().__init__()
        self._model_name = model_name
        self._keys_width = 0

    def compose(self) -> ComposeResult:
        # Again whenever the keys change. Those of the program are first, since the last ones are cut off in a narrow
        # terminal.
        keys = [key for key in super().compose() if isinstance(key, FooterKey)]
        app_actions = [binding.action for binding in FormApp.BINDINGS if isinstance(binding, Binding)]
        order = {action: i for i, action in enumerate(app_actions)}
        yield from sorted(keys, key=lambda key: order.get(key.action, len(order)))
        yield Static(self._model_name, classes='model', markup=False)
        # One space between a key and its description, and one on either side
        self._keys_width = sum(cell_len(key.key_display) + cell_len(key.description) + 3 for key in keys)
        self._fit()

    def on_resize(self) -> None:
        self._fit()

    def _fit(self) -> None:
        self.set_class(self._keys_width + cell_len(self._model_name) + 2 > self.size.width, '-narrow')


class FormApp(TerminalApp[list[Path]]):
    """
    Edit a file in a form. It returns the backups that were made, one for each time the file was saved.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding('ctrl+s', 'save', 'Save', key_display='Ctrl+S', priority=True),
        Binding('ctrl+q', 'quit', 'Quit', key_display='Ctrl+Q', priority=True),
    ]

    DEFAULT_CSS = """
    #title { text-style: bold; padding: 0 1; border-bottom: solid ansi_bright_black; }
    #status { padding: 0 1; border-top: solid ansi_bright_black; }
    """

    def __init__(
        self, file: EditedFile, document: OptionsDocument, *, title: str, status: str = '', has_colors: bool = True
    ):
        """
        :param file: The file.
        :param document: Its text, which may already differ from that in the file.
        :param title: What is shown at the top.
        :param status: What is shown at the bottom at first.
        :param has_colors: Whether to use colors.
        """
        super().__init__(has_colors=has_colors)
        self._file, self._document = file, document
        self._title, self._first_status = title, status
        self._backups: list[Path] = []

    def compose(self) -> ComposeResult:
        yield Static(self._title, id='title', markup=False)
        yield OptionsForm(self._document)
        yield Static(id='status', markup=False)
        yield _ModelFooter(self._document.model_name)

    def on_mount(self) -> None:
        self._show_status(self._first_status)

    def _show_status(self, message: str = '', style: str = '') -> None:
        """
        Show a message at the bottom, or else what state the document is in.
        """
        if not message:
            problems = self._form.problems
            if problems:
                message, style = f'{count_noun(len(problems), "error")}', 'red'
            else:
                message, style = ('Changed, not saved yet', 'yellow') if self._document.has_changes else ('', '')
        # Not `Text(message, style)`, for which textual uses its own colors instead of those of the terminal
        self.screen_stack[0].query_one('#status', Static).update(Text.assemble((message, style)))

    @property
    def _form(self) -> OptionsForm:
        # Also while a question is shown on top of it
        return self.screen_stack[0].query_one(OptionsForm)

    @on(OptionsForm.Changed)
    def _on_changed(self) -> None:
        self._show_status()

    @on(OptionsForm.Failed)
    def _on_failed(self, event: OptionsForm.Failed) -> None:
        self._show_status(event.message, 'red')

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        # Not while a question is waiting for its answer
        return action not in ('save', 'quit') or len(self.screen_stack) == 1

    def action_help_quit(self) -> None:
        # Ctrl+C
        self._show_status('Press Ctrl+Q to quit')

    def action_save(self) -> None:
        self._save(is_last=False)

    async def action_quit(self) -> None:
        if self._form.commit() and not self._document.has_changes:
            self.exit(self._backups)
            return

        def answer(answer: str | None) -> None:
            if answer == 'Save':
                self._save(is_last=True)
            elif answer == 'Discard the changes':
                self.exit(self._backups)

        self.push_screen(QuestionScreen('Save the changes?', ['Save', 'Discard the changes', 'Go on editing']), answer)

    def _save(self, is_last: bool) -> None:
        """
        Check the document, show what it changes, and save it.

        :param is_last: Quit afterwards.
        """
        # Its message would arrive later, and replace the status that is shown here
        with self._form.prevent(OptionsForm.Changed):
            if not self._form.commit():
                return
        text = self._document.text
        if problems := self._form.problems:
            self._form.go_to(problems[0].node)
            if problems[0].node is self._document.root:
                # It isn't at any of the fields
                what = problems[0].message
            else:
                what = f'fix the {"error" if len(problems) == 1 else f"{len(problems)} errors"} first'
            self._show_status(f'Not saved: {what}', 'red')
            return
        errors, warnings = self._file.check(text)
        if errors:
            self._show_status(f'Not saved: {"; ".join(errors)}', 'red')
            return
        if text == self._file.text:
            self._show_status('Nothing was changed')
            return

        def answer(answer: str | None) -> None:
            if answer != 'Save':
                return
            try:
                backup = self._file.save(text)
            except (OSError, ValueError) as e:
                self._show_status(f'Not saved: {e}', 'red')
                return
            self._backups.append(backup)
            self._document.mark_saved()
            self._form.refresh_labels()
            if is_last:
                self.exit(self._backups)
            else:
                self._show_status(f'Saved. The old file is now {backup}', 'green')

        body = Text()
        for warning in warnings:
            body.append(f'Warning: {warning}\n\n', 'yellow')
        body.append_text(Text('\n').join(Text(line, style) for line, style in style_diff(self._file.diff(text))))
        self.push_screen(QuestionScreen('Save these changes?', ['Save', 'Go on editing'], body), answer)
