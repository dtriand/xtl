/*
  What can be done with the tables of a report. Without this script, all of them can still be read, so anything that needs
  it is added here and not in the page.
*/
'use strict';

/** The same as in the JSON file of the report. Its tables and their rows are in the same order as those of the page */
const DATA = JSON.parse(document.getElementById('data').textContent);

/** Compares text as people do: run2 comes before run10 */
const COLLATOR = new Intl.Collator('en', {numeric: true});

/** JSON has no numbers for these, so they are text */
const INFINITIES = new Map([['inf', Infinity], ['-inf', -Infinity]]);

/**
 * What to sort a value by: a number, text, or null if there is none.
 *
 * @param value The value in the data, not its text in the table: 1 min 30 s is 90.
 * @param isTime Whether the column has times. Their text can't be compared, as summer time has another offset.
 */
function getKey(value, isTime) {
  if (value === null || typeof value === 'number') return value;
  if (isTime) return Date.parse(value);
  if (typeof value === 'boolean') return Number(value);
  return INFINITIES.get(value) ?? String(value);
}

/**
 * Make an element.
 *
 * @param attributes Its attributes by their names.
 * @param children The elements and text in it.
 */
function make(tag, attributes = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) element.setAttribute(name, value);
  element.append(...children);
  return element;
}

/** Numbers come before text. */
function compare(a, b) {
  if (typeof a !== typeof b) return typeof a === 'number' ? -1 : 1;
  if (typeof a === 'string') return COLLATOR.compare(a, b);
  return a < b ? -1 : a > b ? 1 : 0;
}

class ReportTable {
  /**
   * @param element The table in the page.
   * @param data The same table in the data.
   */
  constructor(element, data) {
    this.body = element.tBodies[0];
    this.headers = [...element.tHead.rows[0].cells];
    this.columns = data.columns;
    this.name = data.name;
    /** In their original order */
    this.rows = [...this.body.rows].map((row, i) => ({element: row, values: data.rows[i]}));
    /** In the order of the page */
    this.sorted = this.rows;
    this.headers.forEach((header, i) => this.makeSortable(header, this.columns[i]));
  }

  /** Sort by a column with a click on its header, or with the keyboard. */
  makeSortable(header, column) {
    // Not a real button, as browsers leave its text out when the table is copied
    const title = make('span', {role: 'button', tabindex: 0}, ...header.childNodes);
    header.append(title);
    header.classList.add('sortable');
    header.addEventListener('click', () => {
      // Not if its text was selected with the mouse
      if (getSelection().isCollapsed) this.sortNext(header, column);
    });
    header.addEventListener('mousedown', (event) => {
      // Two fast clicks would select a word
      if (event.detail > 1) event.preventDefault();
    });
    title.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault(); // the space key would scroll
      this.sortNext(header, column);
    });
  }

  /** The best values first, or the lowest if neither is better. Then the other way around, then as it was. */
  sortNext(header, column) {
    const first = column.better === 'higher' ? 'descending' : 'ascending';
    const second = first === 'ascending' ? 'descending' : 'ascending';
    this.sort(header, column, {null: first, [first]: second}[header.getAttribute('aria-sort')] ?? null);
  }

  /** @param order Is ascending, descending, or null for the original order. */
  sort(header, column, order) {
    for (const other of this.headers) other.removeAttribute('aria-sort');
    let rows = this.rows;
    if (order !== null) {
      header.setAttribute('aria-sort', order);
      const isTime = header.classList.contains('time');
      const sign = order === 'ascending' ? 1 : -1;
      const keys = new Map(rows.map((row) => [row, getKey(row.values[column.name], isTime)]));
      // Rows without a value are always last, and equal ones stay in their original order
      const known = rows.filter((row) => keys.get(row) !== null);
      const unknown = rows.filter((row) => keys.get(row) === null);
      rows = [...known.sort((a, b) => sign * compare(keys.get(a), keys.get(b))), ...unknown];
    }
    this.sorted = rows;
    this.arrange();
  }

  /**
   * Show only some rows.
   *
   * @param isShown Says it for the directory of a run, or null to show all.
   */
  filter(isShown) {
    // The columns keep their widths, so that nothing moves while someone types
    const widths = this.headers.map((header) => header.getBoundingClientRect().width);
    this.headers.forEach((header, i) => {
      header.style.minWidth = isShown === null ? '' : `${widths[i]}px`;
    });
    for (const row of this.rows) row.element.hidden = isShown !== null && !isShown(row.values.directory);
    this.arrange();
  }

  /** Put the rows in their order. Hidden ones are first, as the last one in the page has no line below it. */
  arrange() {
    const hidden = this.sorted.filter((row) => row.element.hidden);
    const shown = this.sorted.filter((row) => !row.element.hidden);
    for (const row of [...hidden, ...shown]) this.body.append(row.element);
  }
}

/**
 * The pattern for a word of the filter, as in file names: * is any text, ? any character, [0-9] one of a set, and [!0-9]
 * any other. All of them stay in one cell. Null if there is nothing to look for yet, e.g. while a set is typed.
 *
 * @param word The word, in lowercase.
 * @param start What has to be before it, as a regular expression.
 * @param end The same after it.
 */
function makePattern(word, start = '', end = '') {
  const source = word.replace(/\[(!?)([^\]]+)\]|\[[^\]]*$|[\\^$.*+?()[\]{}|]/g, (match, not, set) => {
    if (set !== undefined) return `[${not ? '^\\n' : ''}${set.replace(/[\\^[]/g, '\\$&')}]`;
    if (match === '*') return '[^\\n]*';
    if (match === '?') return '[^\\n]';
    // A set without an end, or a character that isn't special here
    return match.startsWith('[') && word.endsWith(match) ? '' : `\\${match}`;
  });
  if (source === '') return null;
  try {
    return new RegExp(start + source + end, 'u');
  } catch {
    return /(?!)/; // a set that can't be, e.g. [9-0], finds nothing
  }
}

/**
 * What the text of the filter looks for: a pattern for each word, and whether it has to be there or must not.
 *
 * @param text Words, with ! before those that must not be there. Those in quotes are found only as a whole.
 */
function parseFilter(text) {
  const terms = [];
  for (const [, not, quoted, quote, word] of text.toLowerCase().matchAll(/(!?)(?:"([^"]*)("?)|([^\s"]\S*))/g)) {
    if (word === '!') continue; // the rest isn't typed yet
    // Not in a longer name or number. The end is open until there is a second quote
    const pattern =
      word !== undefined
        ? makePattern(word)
        : makePattern(quoted, '(?<![\\p{L}\\p{N}_-]|\\d\\.)', quote && '(?![\\p{L}\\p{N}_-]|\\.\\d)');
    if (pattern !== null) terms.push({pattern, isWanted: not === ''});
  }
  return terms;
}

/** The line above the tables, which filters the runs in all of them. */
class Filter {
  /** In the order of their buttons. Any others are after them */
  static STATUSES = ['completed', 'partial', 'failed', 'cancelled', 'unfinished'];

  static HELP = [
    'Shows runs that have all words, in any column',
    'run[0-9]  one of these characters',
    'run*_b  any text between them, ? for one character',
    '"run1"  only as a whole, not run10',
    '!scaling  runs without it',
  ].join('\n');

  /** @param tables Each ReportTable of the page. */
  constructor(tables) {
    this.tables = tables;
    /** The status of each run, and the text in all of its rows, by its directory */
    this.runs = new Map();
    for (const table of tables) {
      for (const {element, values} of table.rows) {
        const run = this.runs.get(values.directory) ?? {status: null, text: ''};
        // Other tables can have a status that isn't that of the run
        if (table.name === 'runs') run.status = values.status ?? null;
        run.text += [...element.cells].map((cell) => `${cell.textContent}\n`).join('').toLowerCase();
        this.runs.set(values.directory, run);
      }
    }
    // So that P21 finds P 21 too
    for (const run of this.runs.values()) run.text += run.text.replace(/ (?=\d)/g, '');

    /** The statuses that are picked. All are shown if there are none */
    this.picked = new Set();
    this.input = make('input', {
      type: 'text',
      placeholder: 'Filter runs',
      'aria-label': 'Filter runs',
      title: Filter.HELP,
      autocomplete: 'off', // some browsers would fill it in again, but not filter, if the page is reloaded
      spellcheck: 'false',
    });
    this.input.addEventListener('input', () => this.update());
    this.count = make('span', {class: 'dim', role: 'status'});
    this.clear = make('button', {type: 'button', class: 'clear', hidden: ''}, 'Clear');
    this.clear.addEventListener('click', () => this.reset());
    this.buttons = this.makeButtons();
    this.element = make('div', {class: 'filter'}, ...this.buttons, this.input, this.count, this.clear);
  }

  /** One for each status that a run has. */
  makeButtons() {
    const counts = new Map();
    for (const {status} of this.runs.values()) {
      if (status !== null) counts.set(status, (counts.get(status) ?? 0) + 1);
    }
    const known = Filter.STATUSES.filter((status) => counts.has(status));
    const others = [...counts.keys()].filter((status) => !known.includes(status));
    return [...known, ...others].map((status) => {
      const button = make(
        'button',
        {type: 'button', class: `pick ${status}`, 'aria-pressed': 'false'},
        make('span', {}, `${counts.get(status)} ${status}`),
      );
      if (known.includes(status)) button.prepend(make('span', {class: `icon status-${status}`, 'aria-hidden': 'true'}));
      button.addEventListener('click', () => {
        const isPicked = !this.picked.delete(status);
        if (isPicked) this.picked.add(status);
        button.setAttribute('aria-pressed', isPicked);
        this.update();
      });
      return button;
    });
  }

  reset() {
    this.picked.clear();
    for (const button of this.buttons) button.setAttribute('aria-pressed', 'false');
    this.input.value = '';
    this.update();
    // The button is gone now, and the keyboard would start at the top of the page
    this.input.focus();
  }

  /** Show the runs that have one of the statuses, and all of the words. */
  update() {
    const terms = parseFilter(this.input.value);
    const isFiltered = this.input.value.trim() !== '' || this.picked.size > 0;
    const shown = new Set();
    for (const [directory, {status, text}] of this.runs) {
      const isPicked = this.picked.size === 0 || this.picked.has(status);
      if (isPicked && terms.every(({pattern, isWanted}) => pattern.test(text) === isWanted)) shown.add(directory);
    }
    for (const table of this.tables) table.filter(isFiltered ? (directory) => shown.has(directory) : null);
    this.count.textContent = isFiltered ? `${shown.size} of ${this.runs.size} runs` : '';
    this.clear.hidden = !isFiltered;
  }
}

const TABLES = [...document.querySelectorAll('main table')].map((element, i) => new ReportTable(element, DATA.tables[i]));
const FILTER = new Filter(TABLES);
if (FILTER.runs.size > 1) document.querySelector('main section').before(FILTER.element);
