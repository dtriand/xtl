from xtl.cli.autoproc._helpers.run_list import CSV_COLUMNS, create_run_list


def test_run_lists_have_their_own_names(tmp_path):
    files = [create_run_list(tmp_path / 'new' / 'runs.csv') for _ in range(3)]
    assert [file.name for file in files] == ['runs.csv', 'runs_2.csv', 'runs_3.csv']
    assert {file.read_text().splitlines()[0] for file in files} == {f'# {",".join(CSV_COLUMNS)}'}
