"""
The basis of programs that take up the whole terminal, written with textual. They look like the rest of the terminal:
its own background and colors, without animations.
"""

from collections.abc import Sequence
from typing import ClassVar, Generic

from rich.text import Text
from textual.app import App, ComposeResult, ReturnType
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.screen import Screen
from textual.style import Style
from textual.theme import Theme
from textual.widgets import Footer, OptionList, Static

_TERMINAL_THEME = Theme(
    name='terminal',
    ansi=True,
    primary='ansi_blue',
    secondary='ansi_blue',
    warning='ansi_yellow',
    error='ansi_red',
    success='ansi_green',
    accent='ansi_blue',
    foreground='ansi_default',
    background='ansi_default',
    surface='ansi_default',
    panel='ansi_default',
    boost='ansi_default',
    variables={
        'ansi-background': 'ansi_default',
        'ansi-foreground': 'ansi_default',
        'border': 'ansi_blue',
        'border-blurred': 'ansi_default',
        # What is selected is reversed, which can be read on any background
        'block-cursor-foreground': 'ansi_default',
        'block-cursor-background': 'ansi_default',
        'block-cursor-text-style': 'reverse',
        'block-cursor-blurred-foreground': 'ansi_default',
        'block-cursor-blurred-background': 'ansi_default',
        'block-cursor-blurred-text-style': 'bold',
        'block-hover-background': 'ansi_default',
        'footer-foreground': 'ansi_default',
        'footer-background': 'ansi_default',
        'footer-item-background': 'ansi_default',
        'footer-key-foreground': 'ansi_blue',
        'footer-key-background': 'ansi_default',
        'footer-description-foreground': 'ansi_default',
        'footer-description-background': 'ansi_default',
    },
)


class TerminalApp(App[ReturnType], Generic[ReturnType]):
    """
    A program that looks like the terminal that it runs in. Styles of a subclass go into its ``DEFAULT_CSS``, since its
    ``CSS`` would replace those here.
    """

    ENABLE_COMMAND_PALETTE = False

    CSS = """
    * {
        scrollbar-size-vertical: 1;
        scrollbar-background: ansi_default;
        scrollbar-background-hover: ansi_default;
        scrollbar-background-active: ansi_default;
        scrollbar-color: ansi_bright_black;
        scrollbar-color-hover: ansi_blue;
        scrollbar-color-active: ansi_blue;
        scrollbar-corner-color: ansi_default;
    }
    Input, Input:focus {
        background-tint: transparent;
        border: round $border-blurred;
        padding: 0 1;
        height: 3;
        &:focus { border: round $border; }
        &.-wrong, &.-wrong:focus { border: round $error; }
        &> .input--cursor, &> .input--selection {
            background: ansi_default;
            color: ansi_default;
            text-style: reverse;
        }
    }
    OptionList, OptionList:focus {
        background-tint: transparent;
        border: round $border-blurred;
        &:focus { border: round $border; }
        &> .option-list--option-highlighted { text-style: $block-cursor-blurred-text-style; }
        &:focus > .option-list--option-highlighted { text-style: $block-cursor-text-style; }
        /* Used from another widget, which has the focus */
        &.-remote { border: none; }
        &.-remote > .option-list--option-highlighted { text-style: $block-cursor-text-style; }
    }
    Tree, Tree:focus {
        background-tint: transparent;
        &> .tree--guides, &> .tree--guides-hover, &> .tree--guides-selected {
            color: ansi_bright_black;
            text-style: none;
        }
    }
    """

    def __init__(self, *, has_colors: bool = True):
        """
        :param has_colors: Without them, only bold, dim and reversed text is used. The environment variable
            ``NO_COLOR`` turns them off too.
        """
        super().__init__(ansi_color=True)
        if not has_colors and not self.no_color:
            from textual.filter import NoColor

            self.no_color = True
            self._filters.append(NoColor())
        self.register_theme(_TERMINAL_THEME)
        self.theme = _TERMINAL_THEME.name
        self.animation_level = 'none'


class ChoiceList(OptionList):
    """
    A list to choose from, with the selected option reversed. Textual's own list ignores that style.
    """

    def get_visual_style(self, *component_classes: str, partial: bool = False) -> Style:
        style = super().get_visual_style(*component_classes, partial=partial)
        if component_classes and self.get_component_styles(*component_classes).text_style.reverse:
            style += Style(reverse=True)
        return style


class QuestionScreen(Screen[str | None]):
    """
    Ask something, with the answers to choose from. The result is the answer, or None if it was closed without one.
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        # The answers have the focus, but these scroll the text
        Binding('pageup', 'scroll_text(-1)', 'Scroll up', key_display='PgUp', priority=True),
        Binding('pagedown', 'scroll_text(1)', 'Scroll down', key_display='PgDn', priority=True),
        Binding('escape', 'dismiss', 'Back', key_display='Esc'),
    ]

    DEFAULT_CSS = """
    QuestionScreen {
        & > .question { text-style: bold; padding: 0 1; }
        & > VerticalScroll { height: auto; max-height: 1fr; padding: 1; }
        & > OptionList { height: auto; margin: 0 0 1 0; }
    }
    """

    def __init__(self, question: str, answers: Sequence[str], text: Text | str = ''):
        """
        :param question: The question.
        :param answers: The answers. The first one is selected.
        :param text: What the question is about, shown below it. It may be longer than the screen.
        """
        super().__init__()
        self._question, self._answers, self._text = question, answers, text

    def compose(self) -> ComposeResult:
        yield Static(self._question, classes='question', markup=False)
        with VerticalScroll(can_focus=False):
            yield Static(self._text, markup=False)
        yield ChoiceList(*(Text(answer) for answer in self._answers))
        yield Footer()

    def on_mount(self) -> None:
        answers = self.query_one(OptionList)
        answers.highlighted = 0
        answers.focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self._answers[event.option_index])

    def action_scroll_text(self, direction: int) -> None:
        text = self.query_one(VerticalScroll)
        text.scroll_relative(y=direction * max(text.size.height - 1, 1))
