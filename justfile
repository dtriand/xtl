# Short commands for developing XTL: `just` lists them, `just test` runs one

set windows-shell := ["powershell.exe", "-NoLogo", "-NoProfile", "-Command"]

# Without `--no-sync`, uv would update the environment first, and remove the packages of the extras
run := "uv run --no-sync"
docs := "docs/build"

# List all commands
[private]
default:
    @just --list --unsorted

# Run the tests, or only some, e.g. `just test tests/cli`
[group('check')]
test *args:
    {{ run }} pytest {{ args }}

# NB: The WSL tests in `tests/automate` fail in parallel; more than 8 workers were slower (with 20 CPUs)
# Run the tests in parallel, all but `tests/automate`; if one fails, try it alone with `just test`
[group('check')]
test-fast *args:
    {{ run }} pytest -n 8 --dist worksteal --ignore=tests/automate {{ args }}

# Run the tests and report what they cover, also in `htmlcov`
[group('check')]
cov *args:
    {{ run }} pytest --cov --cov-report=term --cov-report=html {{ args }}

# Check and format all files with the pre-commit hooks
[group('check')]
lint:
    {{ run }} pre-commit run --all-files

# Check the types and imports of xtl-core; the findings of ty are only shown, as in CI
[group('check')]
[working-directory('packages/xtl-core')]
types:
    {{ run }} basedpyright
    {{ run }} lint-imports
    -{{ run }} ty check

# Run everything before a push: lint, types, docs and tests
[group('check')]
check: lint types docs test

# Run the tests as CI does, e.g. `just tox -e py313`
[group('check')]
tox *args:
    uvx --with tox-uv tox {{ args }}

# Build the docs, and print only what is wrong
[group('docs')]
docs:
    {{ run }} sphinx-build -q -E -b html docs/source {{ docs }}

# Open the docs in the browser
[group('docs')]
docs-open:
    {{ run }} python -m webbrowser "file:///{{ trim_start_match(replace(justfile_directory(), '\', '/'), '/') }}/{{ docs }}/index.html"

# Update the environment to `uv.lock`, with all extras and tools
[group('housekeeping')]
sync:
    uv sync --all-packages --all-extras --all-groups

# Build the assets of the package: the icons in `assets`, in the colors of the light and dark themes
[group('housekeeping')]
assets *args:
    {{ run }} python assets/build.py {{ args }}

# Delete the docs, and the files of ruff and coverage
[group('housekeeping')]
clean:
    {{ run }} ruff clean
    {{ run }} coverage erase
    {{ run }} sphinx-build -M clean docs/source {{ docs }}

# Show the pictures of the help, e.g. `just ascii density Phe`
[private]
ascii *args:
    {{ run }} python -m xtl.cli.utilities.art.tools.gallery {{ args }}
