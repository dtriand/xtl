import io

import pytest

from tests.cli.admin.logs.conftest import TIME, show, styles, write
from xtl.cli.admin.logs._helpers.tree import make_tree, print_tree
from xtl.shared.cli.log_files import LogFile
from xtl.tui.console import LoggedConsole


class TestTree:
    TEXT = (
        f'{TIME}02,000 INFO     [AsyncPool#Xa.Outer|1] later\n'
        f'{TIME}01,000 DEBUG    [AsyncPool#Xa.Outer|1] earlier\n'
        'printed\n\n  text\n'
        f'{TIME}02,500 INFO     [AsyncPool#Xa.Outer|1.Pool#Yb.Fit|2] Executing step 1/2: prepare\n'
        f'{TIME}03,000 WARNING [AsyncPool#Xa.Outer|1.Pool#Yb.Fit|2.1] slow\n'
        f'{TIME}03,000 INFO     [AsyncPool#Xa.Outer|2] fine\n'
        f'{TIME}04,000 ERROR    [library.part] broken\n'
        'Traceback (most recent call last):\n'
        'ValueError: broken\n'
    )

    @staticmethod
    def get_labels(log: LogFile) -> dict[str, dict[str, str]]:
        """What is on the branches, with the parts that have a style."""
        console = LoggedConsole(file=io.TextIOWrapper(io.BytesIO(), encoding='utf-8'))
        labels, trees = {}, [make_tree(log, log.entries, console)]
        while trees:
            tree = trees.pop()
            labels[tree.label.plain] = styles(tree.label)
            trees += tree.children
        return labels

    @staticmethod
    def print(log: LogFile, encoding: str = 'utf-8', **kwargs) -> list[str]:
        """The lines that a console prints."""
        console = LoggedConsole(file=io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline='\n'), **kwargs)
        print_tree(console, make_tree(log, log.entries, console))
        console.file.flush()
        return console.file.buffer.getvalue().decode(encoding).splitlines()

    def test_tree(self):
        write('xtl.test fit a.dat', text=self.TEXT)
        assert show('1', '--tree').splitlines() == [
            'xtl.test fit a.dat',
            '├── printed',
            '│     text',
            '├── AsyncPool#Xa',
            '│   ├── Outer|1',
            '│   │   ├── 15:45:01,000 DEBUG    earlier',
            '│   │   ├── 15:45:02,000 INFO     later',
            '│   │   └── Pool#Yb',
            '│   │       └── Fit|2',
            '│   │           ├── 15:45:02,500 INFO     Executing step 1/2: prepare',
            '│   │           └── Fit|2.1: prepare',
            '│   │               └── 15:45:03,000 WARNING  slow',
            '│   └── Outer|2',
            '│       └── 15:45:03,000 INFO     fine',
            '└── library.part',
            '    └── 15:45:04,000 ERROR    broken',
            '        Traceback (most recent call last):',
            '        ValueError: broken',
        ]

    def test_only_some(self):
        """Branches without anything to show are left out."""
        write('xtl.test fit', text=self.TEXT)
        assert show('1', '--tree', '--errors', '--hide', 'time,pool').splitlines() == [
            'xtl.test fit',
            '├── Outer|1',
            '│   └── Fit|2',
            '│       └── Fit|2.1: prepare',
            '│           └── WARNING  slow',
            '└── library.part',
            '    └── ERROR    broken',
            '        Traceback (most recent call last):',
            '        ValueError: broken',
        ]

    def test_no_messages(self):
        write('xtl.test fit')
        assert show('1', '--tree', '--errors') == 'No warnings or errors found\n'
        assert show('1', '--tree') == 'xtl.test fit\n'

    @pytest.mark.parametrize(
        'name, labels',
        [
            ('Fit|1.2', ['Fit|1', 'Fit|1.2']),
            ('Fit|1.2.3', ['Fit|1', 'Fit|1.2', 'Fit|1.2.3']),
            ('Fit|1.1.3', ['Fit|1', 'Fit|1.1: first', 'Fit|1.1.3']),
            # IDs that a pool didn't make
            ('my.job.1', ['my.job', 'my.job.1: own']),
            ('my.job.2', ['my.job.2']),
        ],
    )
    def test_steps(self, name, labels):
        text = f'{TIME}00,000 INFO     [Fit|1] Executing step 1/2: first\n'
        text += f'{TIME}00,000 INFO     [my.job] Skipping step 1/2: own\n{TIME}01,000 ERROR    [{name}] a\n'
        write('xtl.test fit', text=text)
        _, *lines, _ = show('1', '--tree', '--errors').splitlines()
        assert [line.lstrip().removeprefix('└── ') for line in lines] == labels

    def test_colors(self):
        """Names of jobs have the color of the worst message in them. What the tree is drawn with has none."""
        labels = self.get_labels(write('xtl.test fit', text=self.TEXT))
        assert labels['15:45:01,000 DEBUG    earlier'] == {'15:45:01,000': 'muted', 'DEBUG   ': 'logging.level.debug'}
        assert labels['Outer|1'] == {'Outer|1': 'bold yellow'}
        assert labels['Outer|2'] == {'Outer|2': 'bold blue'}
        assert labels['AsyncPool#Xa'] == {'AsyncPool#Xa': 'secondary_muted'}

    def test_colors_of_steps(self):
        """They have the color of their job, but the jobs that they start have their own."""
        messages = [
            ('WARNING', 'Fit|1'),
            ('INFO', 'Fit|1.1'),
            ('DEBUG', 'Fit|1.1.2'),
            ('INFO', 'Fit|1.1.Pool#Xa.Sub|1'),
        ]
        text = ''.join(f'{TIME}00,000 {level:8} [{name}] a\n' for level, name in messages)
        labels = self.get_labels(write('xtl.test fit', text=text))
        assert {name: found[name] for name, found in labels.items() if '|' in name} == {
            'Fit|1': 'bold yellow',
            'Fit|1.1': 'bold yellow',
            'Fit|1.1.2': 'bold yellow',
            'Sub|1': 'bold blue',
        }

    @pytest.mark.parametrize('is_terminal', [True, False])
    def test_folded(self, is_terminal):
        """In a terminal, long lines stay in their branch. Another program gets them whole."""
        messages = [f'{TIME}02,000 INFO     [Pool#Xa.Fit|1] {message}\n' for message in ('word ' * 60, 'b')]
        log = write('xtl.test fit', text=''.join(messages))
        lines = self.print(log, force_terminal=is_terminal, color_system=None, width=60)
        folded = [line for line in lines if 'word' in line]
        if is_terminal:
            assert len(folded) > 5 and max(map(len, lines)) <= 60
            assert {line[:12] for line in folded} == {'        ├── ', '        │   '}
        else:
            assert len(folded) == 1 and folded[0].count('word') == 60
        assert lines[-1] == '        └── 15:45:02,000 INFO     b'

    def test_ascii(self):
        lines = self.print(write('xtl.test fit', text='é │\n' + self.TEXT), encoding='ascii')
        assert lines[1:5] == ['+-- ? ?', '+-- printed', '|     text', '+-- AsyncPool#Xa']
        assert lines[-4] == '`-- library.part'

    def test_deeper_than_the_terminal(self):
        name = '.'.join(f'Pool#X{i}.Fit|{i}' for i in range(10))
        log = write('xtl.test fit', text=f'{TIME}02,000 INFO     [{name}] some words\n')
        assert 'Fit|0' in ' '.join(self.print(log, force_terminal=True, color_system=None, width=30))
