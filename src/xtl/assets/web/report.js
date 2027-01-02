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
    /** In their original order */
    this.rows = [...this.body.rows].map((row, i) => ({element: row, values: data.rows[i]}));
    this.headers.forEach((header, i) => this.makeSortable(header, this.columns[i]));
  }

  /** Sort by a column with a click on its header, or with the keyboard. */
  makeSortable(header, column) {
    // Not a real button, as browsers leave its text out when the table is copied
    const title = document.createElement('span');
    title.setAttribute('role', 'button');
    title.tabIndex = 0;
    title.append(...header.childNodes);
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
    for (const row of rows) this.body.append(row.element);
  }
}

document.querySelectorAll('main table').forEach((element, i) => new ReportTable(element, DATA.tables[i]));
