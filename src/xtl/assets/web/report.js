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

/**
 * The number in a text that people read or type, e.g. 1,234 or 1 min 30 s, which is in seconds. Null if it isn't one.
 */
function parseNumber(text) {
  const plain = text.trim().replace(/,(?=\d{3}(?!\d))/g, '');
  if (plain !== '' && Number.isFinite(Number(plain))) return Number(plain);
  const parts = [...plain.matchAll(/(\d+(?:\.\d+)?) *(h|min|s)(?![a-z])/g)];
  if (parts.length === 0 || plain.replace(/(\d+(?:\.\d+)?) *(h|min|s)(?![a-z])/g, '').trim() !== '') return null;
  return parts.reduce((sum, [, number, unit]) => sum + number * {h: 3600, min: 60, s: 1}[unit], 0);
}

/** Numbers come before text. */
function compare(a, b) {
  if (typeof a !== typeof b) return typeof a === 'number' ? -1 : 1;
  if (typeof a === 'string') return COLLATOR.compare(a, b);
  return a < b ? -1 : a > b ? 1 : 0;
}

/** Which values of a column are shown, if it has few different ones: each can be picked. */
class ValueChoice {
  /** How many different values can be picked from */
  static MAX = 20;

  /** @param texts The text in the cell of each row. */
  constructor(texts) {
    this.texts = texts;
    /** Those that aren't shown */
    this.hidden = new Set();
    const values = [...new Set(texts.values())].sort(COLLATOR.compare);
    this.values = [...values.filter((text) => text !== ''), ...values.filter((text) => text === '')];
  }

  isActive() {
    return this.hidden.size > 0;
  }

  allows(row) {
    return !this.hidden.has(this.texts.get(row));
  }

  reset() {
    this.hidden.clear();
  }

  /** What is in the menu. @param update Is called after each change. */
  makeContent(update) {
    const pick = (text) => () => {
      if (!this.hidden.delete(text)) this.hidden.add(text);
      update();
    };
    const pickAll = () => {
      this.hidden = new Set(this.isActive() ? [] : this.values);
      update();
    };
    return [
      // First, as one value alone is picked with it: none, and then the value
      {text: 'All', isOn: () => !this.isActive(), stays: true, run: pickAll},
      null,
      ...this.values.map((text) => ({
        text: text || '(empty)',
        isOn: () => !this.hidden.has(text),
        stays: true,
        run: pick(text),
      })),
    ];
  }
}

/** Which values of a column are shown, if it has numbers or times: from one to another, and a part of them. */
class ValueRange {
  /**
   * @param column The column in the data.
   * @param items The number and the text of each row. The number is null if there is none.
   * @param isTime Whether they are times.
   */
  constructor(column, items, isTime) {
    this.items = items;
    this.isTime = isTime;
    this.unit = column.unit;
    /** From the lowest to the highest */
    this.sorted = [...items.values()].filter(({number}) => number !== null).sort((a, b) => a.number - b.number);
    const [high, low] = isTime
      ? ['Latest', 'Earliest']
      : {higher: ['Best', 'Worst'], lower: ['Worst', 'Best']}[column.better] ?? ['Highest', 'Lowest'];
    /** The names of both ends, the best one first */
    this.ends = column.better === 'lower' ? [['low', low], ['high', high]] : [['high', high], ['low', low]];
    this.reset();
  }

  reset() {
    /** What is typed. Empty for no limit */
    this.typed = {from: '', to: '', percent: ''};
    this.end = this.ends[0][0];
    this.hasEmpty = false;
    this.apply();
  }

  /** Find the limits in what is typed. What isn't complete, or wrong, is none. */
  apply() {
    const {from, to, percent} = this.typed;
    /** What a value has to pass */
    this.tests = [];
    this.wrong = new Set();
    const add = (name, text, makeTest) => {
      if (text.trim() === '') return;
      const test = makeTest(text.trim());
      if (test === null) this.wrong.add(name);
      else this.tests.push(test);
    };
    add('from', from, (text) => this.makeBound(text, (order) => order >= 0));
    add('to', to, (text) => this.makeBound(text, (order) => order <= 0));
    add('percent', percent, (text) => {
      const part = parseNumber(text.replace(/%$/, ''));
      if (part === null || part <= 0 || part > 100) return null;
      const count = Math.ceil((part * this.sorted.length) / 100);
      // Equal values are in or out together
      if (this.end === 'high') return ({number}) => number >= this.sorted.at(-count).number;
      return ({number}) => number <= this.sorted[count - 1].number;
    });
  }

  /** @param isInside Says it for -1, 0 or 1: whether a value is below, at, or above the bound. */
  makeBound(text, isInside) {
    if (this.isTime) {
      // As in the cells, which can be compared as text. 2026-01-31 is all of that day, also as the last one
      if (!/^\d{4}(-\d\d(-\d\d( \d\d(:\d\d(:\d\d)?)?)?)?)?$/.test(text)) return null;
      return (item) => isInside(compare(item.text.slice(0, text.length), text));
    }
    const bound = parseNumber(text);
    // Numbers as they are shown, as nobody can see that 95.0 is a bit less
    return bound === null ? null : (item) => isInside(compare(parseNumber(item.text) ?? item.number, bound));
  }

  isActive() {
    return this.tests.length > 0;
  }

  allows(row) {
    const item = this.items.get(row);
    return item.number === null ? this.hasEmpty : this.tests.every((test) => test(item));
  }

  /** What is in the menu. @param update Is called after each change. */
  makeContent(update) {
    const inputs = {};
    const addInput = (name, attributes) => {
      const input = make('input', {type: 'text', autocomplete: 'off', spellcheck: 'false', ...attributes});
      input.value = this.typed[name];
      input.addEventListener('input', change);
      inputs[name] = input;
      return input;
    };
    const change = () => {
      for (const name in inputs) this.typed[name] = inputs[name].value;
      this.end = ends.value;
      this.hasEmpty = empty.checked;
      this.apply();
      for (const name in inputs) inputs[name].setAttribute('aria-invalid', this.wrong.has(name));
      update();
    };
    const ends = make('select', {'aria-label': 'Which end'}, ...this.ends.map(([end, text]) => {
      return make('option', {value: end}, text);
    }));
    ends.value = this.end;
    ends.addEventListener('change', change);
    const empty = make('input', {type: 'checkbox'});
    empty.checked = this.hasEmpty;
    empty.addEventListener('change', change);
    const clear = make('button', {type: 'button'}, 'Clear');
    clear.addEventListener('click', () => {
      for (const name in inputs) inputs[name].value = '';
      empty.checked = false;
      change();
      inputs.from.focus();
    });

    const [first, last] = [this.sorted[0].text, this.sorted.at(-1).text];
    // Some have their units in their text, e.g. 1 min 30 s
    const unit = Number.isFinite(Number(last)) ? this.unit : '';
    const content = make(
      'div',
      {class: 'range'},
      make('label', {}, make('span', {}, 'From'), addInput('from', {placeholder: first}), unit),
      make('label', {}, make('span', {}, 'To'), addInput('to', {placeholder: last}), unit),
      make('div', {}, ends, addInput('percent', {'aria-label': 'Percent', placeholder: '100'}), '% of the rows'),
    );
    if (this.sorted.length < this.items.size) content.append(make('label', {}, empty, 'Include missing'));
    content.append(clear);
    for (const name of this.wrong) inputs[name].setAttribute('aria-invalid', 'true');
    return content;
  }
}

/**
 * What limits the values of a column. Null if they are all the same, or if there are too many to pick from.
 *
 * @param column The column in the data.
 * @param rows The rows of the table.
 * @param cells The cells of the column, that of the header first.
 */
function makeLimit(column, rows, cells) {
  const texts = new Map(rows.map((row, i) => [row, cells[i + 1].textContent.trim()]));
  const count = new Set(texts.values()).size;
  const isTime = cells[0].classList.contains('time');
  if (count < 2) return null;
  if (!isTime && !cells[0].classList.contains('number')) {
    return count <= ValueChoice.MAX ? new ValueChoice(texts) : null;
  }
  const items = rows.map((row) => {
    const key = getKey(row.values[column.name], isTime);
    return [row, {number: typeof key === 'number' ? key : null, text: texts.get(row)}];
  });
  return new ValueRange(column, new Map(items), isTime);
}

/**
 * A list of what can be done, which opens beside a button or the mouse, and can open others beside it. Each entry has a
 * text, and:
 * - run: what it does. The menu closes after it, unless it has `stays`
 * - isOn: says whether it has a tick
 * - content: gives the entries of another menu, or an element with anything else in it
 * - isOff, title: whether it can't be used, and why
 * Null is a line between entries.
 */
class Menu {
  /** Those that are open, each beside an entry of the one before */
  static all = [];

  /** What has the keyboard again when all are closed */
  static opener = null;

  /** @param box Where it opens, e.g. below a button. */
  static open(entries, box, opener) {
    Menu.close();
    Menu.opener = opener;
    opener.setAttribute('aria-expanded', 'true');
    new Menu(entries, box).focus();
  }

  /** Open it below a button, or close it if it's that of the button. */
  static toggle(entries, button) {
    if (button.getAttribute('aria-expanded') === 'true') Menu.leave();
    else Menu.open(entries, button.getBoundingClientRect(), button);
  }

  /** Close all, or only those after the first few. */
  static close(count = 0) {
    for (const menu of Menu.all.splice(count)) {
      menu.element.remove();
      menu.parent?.setAttribute('aria-expanded', 'false');
    }
    if (count === 0) Menu.opener?.setAttribute('aria-expanded', 'false');
  }

  /** Close all, and go on with the keyboard where they were opened. */
  static leave() {
    Menu.close();
    Menu.opener?.focus();
  }

  /** @param parent The entry that opens it, if it's beside another menu. */
  constructor(content, box, parent = null) {
    this.parent = parent;
    this.level = Menu.all.length;
    /** What to do when something was changed, so that the ticks are right */
    this.updates = [];
    if (content instanceof Element) {
      this.element = make('div', {class: 'menu', role: 'group', 'aria-label': parent.textContent}, content);
    } else {
      const entries = content.map((entry) => (entry === null ? make('hr') : this.makeEntry(entry)));
      this.element = make('div', {class: 'menu', role: 'menu'}, ...entries);
    }
    parent?.setAttribute('aria-expanded', 'true');
    Menu.all.push(this);
    document.body.append(this.element);
    this.place(box);
  }

  makeEntry(entry) {
    const button = make('button', {type: 'button', role: 'menuitem'}, entry.text);
    button.disabled = entry.isOff ?? false;
    if (entry.title) button.title = entry.title;
    if (entry.isOn !== undefined) {
      button.setAttribute('role', 'menuitemcheckbox');
      const update = () => button.setAttribute('aria-checked', entry.isOn());
      this.updates.push(update);
      update();
    }
    const open = () => {
      Menu.close(this.level + 1);
      const box = button.getBoundingClientRect();
      return new Menu(entry.content(), box, button);
    };
    if (entry.content !== undefined) button.setAttribute('aria-haspopup', 'true');
    button.addEventListener('click', () => {
      if (entry.content !== undefined) {
        open().focus();
        return;
      }
      entry.run();
      if (entry.stays) for (const update of this.updates) update();
      else Menu.leave();
    });
    button.addEventListener('pointerenter', () => {
      // Not away from a field that someone types in
      if (document.activeElement.closest('.range') !== null) return;
      button.focus({preventScroll: true});
      if (button.getAttribute('aria-expanded') === 'true') return;
      if (entry.content === undefined || button.disabled) Menu.close(this.level + 1);
      else open();
    });
    return button;
  }

  /** In the window: below the box or to the right of its parent, or on the other side if there is no space. */
  place(box) {
    const margin = 6;
    const {width, height} = this.element.getBoundingClientRect();
    let [x, y] = this.parent === null ? [box.left, box.bottom + 4] : [box.right + 4, box.top];
    if (x + width > innerWidth - margin) x = this.parent === null ? box.right - width : box.left - width - 4;
    this.element.style.left = `${Math.max(margin, Math.min(x, innerWidth - width - margin))}px`;
    this.element.style.top = `${Math.max(margin, Math.min(y, innerHeight - height - margin))}px`;
  }

  /** What can have the keyboard. */
  list() {
    return [...this.element.querySelectorAll('button:enabled, input, select')];
  }

  focus() {
    this.list()[0]?.focus();
  }

  static onKey(event) {
    if (Menu.all.length === 0) return;
    const active = document.activeElement;
    const menu = Menu.all.find(({element}) => element.contains(active)) ?? Menu.all.at(-1);
    const isField = active.matches('input, select');
    const buttons = menu.list();
    const i = buttons.indexOf(active);
    if (event.key === 'Escape' || (event.key === 'Enter' && isField)) Menu.leave();
    else if (isField) return;
    else if (event.key === 'ArrowDown') buttons[(i + 1) % buttons.length].focus();
    else if (event.key === 'ArrowUp') buttons.at(i - 1).focus();
    else if (event.key === 'ArrowRight' && active.hasAttribute('aria-haspopup')) active.click();
    else if (event.key === 'ArrowLeft' && menu.parent !== null) {
      Menu.close(menu.level);
      menu.parent.focus();
    } else return;
    event.preventDefault();
  }

  /** Close them if something else is used. */
  static onPointer(event) {
    if (event.target.closest('.menu') === null && !Menu.opener?.contains(event.target)) Menu.close();
  }
}

class ReportTable {
  /**
   * @param element The table in the page.
   * @param data The same table in the data.
   */
  constructor(element, data) {
    this.element = element;
    this.body = element.tBodies[0];
    this.name = data.name;
    /** In their original order */
    this.rows = [...this.body.rows].map((row, i) => ({element: row, values: data.rows[i]}));
    /** In the order of the page */
    this.sorted = this.rows;
    /** Says for the directory of a run if the filter of the page shows it. Null if it shows all */
    this.isInFilter = null;

    const lines = [element.tHead.rows[0], ...this.body.rows];
    const hasKeys = data.columns.some((column) => column.is_key && column.name !== 'directory');
    this.columns = data.columns.map((column, i) => {
      const cells = lines.map((line) => line.cells[i]);
      const hasMessage = column.name === 'message' && data.rows.some((row) => row.message);
      return {
        ...column,
        title: cells[0].textContent,
        header: cells[0],
        cells,
        /** Whether it's shown at first. The names of the runs always are */
        isFirst: i === 0 || !hasKeys || column.is_key || hasMessage,
        limit: makeLimit(column, this.rows, cells),
      };
    });
    /** Those that stay when the table scrolls. The names of the runs always do */
    this.frozen = [this.columns[0]];
    /** All columns, in the order of the page */
    this.order = this.columns;
    for (const column of this.columns) {
      column.isShown = column.isFirst;
      this.makeSortable(column);
      this.addMenu(column);
    }
    if (this.columns.length > 1) this.addTools();
    this.layout();
  }

  /** Sort by a column with a click on its header, or with the keyboard. */
  makeSortable(column) {
    const header = column.header;
    // Not a real button, as browsers leave its text out when the table is copied
    const title = make('span', {role: 'button', tabindex: 0}, ...header.childNodes);
    header.append(title);
    header.classList.add('sortable');
    header.addEventListener('click', () => {
      // Not if its text was selected with the mouse
      if (getSelection().isCollapsed) this.sortNext(column);
    });
    header.addEventListener('mousedown', (event) => {
      // Two fast clicks would select a word
      if (event.detail > 1) event.preventDefault();
    });
    title.addEventListener('keydown', (event) => {
      if (event.key !== 'Enter' && event.key !== ' ') return;
      event.preventDefault(); // the space key would scroll
      this.sortNext(column);
    });
  }

  /** The menu of a column: with a right click on its header, or with the button that is added to it. */
  addMenu(column) {
    const label = `Options of ${column.title}`;
    const button = make('button', {type: 'button', class: 'options', 'aria-label': label, 'aria-haspopup': 'menu'});
    column.header.append(button);
    button.addEventListener('click', (event) => {
      event.stopPropagation(); // the header would be sorted
      Menu.toggle(this.listOptions(column), button);
    });
    column.header.addEventListener('contextmenu', (event) => {
      event.preventDefault();
      const [x, y] = [event.clientX, event.clientY];
      Menu.open(this.listOptions(column), {left: x, right: x, top: y, bottom: y}, button);
    });
  }

  /** What is in the menu of a column. */
  listOptions(column) {
    const isFixed = column === this.columns[0];
    const isSorted = (order) => () => column.header.getAttribute('aria-sort') === order;
    const isUnsorted = () => this.columns.every(({header}) => !header.hasAttribute('aria-sort'));
    return [
      {
        text: 'Sort',
        content: () => [
          {text: 'Ascending', isOn: isSorted('ascending'), run: () => this.sort(column, 'ascending')},
          {text: 'Descending', isOn: isSorted('descending'), run: () => this.sort(column, 'descending')},
          {text: 'Original order', isOn: isUnsorted, run: () => this.sort(column, null)},
        ],
      },
      {
        text: 'Values',
        isOff: column.limit === null,
        title: column.limit === null ? 'All are the same, or too many are different' : '',
        content: () => column.limit.makeContent(() => this.update()),
      },
      null,
      {text: 'Freeze', isOff: isFixed, isOn: () => this.frozen.includes(column), run: () => this.freeze(column)},
      {
        text: 'Hide',
        isOff: isFixed,
        run: () => {
          this.show(column, false);
          Menu.opener = this.picker; // the header is gone
        },
      },
    ];
  }

  /** The buttons beside the name of the table. */
  addTools() {
    const addButton = (text, attributes, run) => {
      const button = make('button', {type: 'button', ...attributes}, text);
      button.addEventListener('click', () => run(button));
      return button;
    };
    /** How many rows are left by the limits of the columns */
    this.count = make('span', {class: 'dim', 'aria-live': 'polite'});
    this.picker = addButton('Columns', {'aria-haspopup': 'menu'}, (button) => Menu.toggle(this.listColumns(), button));
    this.shading = addButton('Shading', {'aria-pressed': 'true'}, () => this.shade(!this.isShaded()));
    this.shading.hidden = this.element.querySelector('.best1') === null;
    const reset = addButton('Reset', {}, () => this.reset());
    const tools = make('div', {class: 'tools'}, this.picker, this.shading, reset, this.count);
    this.element.closest('section').querySelector('h2').after(tools);
  }

  /** What is in the menu of all columns. It stays open, to pick several. */
  listColumns() {
    const columns = this.columns.slice(1);
    const pick = (isPicked) => () => {
      for (const column of columns) column.isShown = isPicked(column);
      this.layout();
    };
    return [
      ...columns.map((column) => ({
        text: column.title,
        isOn: () => column.isShown,
        stays: true,
        run: () => this.show(column, !column.isShown),
      })),
      null,
      {text: 'Reset columns', stays: true, run: pick((column) => column.isFirst)},
      {text: 'All', stays: true, run: pick(() => true)},
    ];
  }

  show(column, isShown) {
    column.isShown = isShown;
    this.layout();
  }

  /** Move a column beside those that stay when the table scrolls, or back to its place. */
  freeze(column) {
    const others = this.frozen.filter((other) => other !== column);
    this.frozen = others.length < this.frozen.length ? others : [...others, column];
    this.layout();
  }

  isShaded() {
    return !this.element.classList.contains('plain');
  }

  /** Whether the best values have a color. */
  shade(isShaded) {
    this.element.classList.toggle('plain', !isShaded);
    this.shading.setAttribute('aria-pressed', isShaded);
  }

  /** Everything as it was at first, except for the filter of the page. */
  reset() {
    for (const column of this.columns) {
      column.isShown = column.isFirst;
      column.limit?.reset();
    }
    this.frozen = [this.columns[0]];
    this.shade(true);
    this.sort(null, null);
    this.update();
    this.element.closest('.scroll').scrollTo(0, 0);
  }

  /** Put the columns in their order, and those that are frozen each beside the one before. */
  layout() {
    const order = [...this.frozen, ...this.columns.filter((column) => !this.frozen.includes(column))];
    if (order.some((column, i) => column !== this.order[i])) {
      this.order = order;
      const lines = [this.element.tHead.rows[0], ...this.rows.map((row) => row.element)];
      lines.forEach((line, i) => line.append(...order.map((column) => column.cells[i])));
    }
    const frozen = this.frozen.filter((column) => column.isShown);
    for (const column of this.columns) {
      for (const cell of column.cells) {
        cell.hidden = !column.isShown;
        cell.classList.toggle('frozen', frozen.includes(column));
        cell.classList.toggle('edge', column === frozen.at(-1));
        cell.style.left = '';
      }
    }
    // Only now, as the last one has a line beside it. Not rounded, so that there is no gap between them
    let left = 0;
    for (const column of frozen) {
      const width = column.header.getBoundingClientRect().width;
      for (const cell of column.cells) cell.style.left = `${left}px`;
      left += width;
    }
  }

  /** The best values first, or the lowest if neither is better. Then the other way around, then as it was. */
  sortNext(column) {
    const first = column.better === 'higher' ? 'descending' : 'ascending';
    const second = first === 'ascending' ? 'descending' : 'ascending';
    this.sort(column, {null: first, [first]: second}[column.header.getAttribute('aria-sort')] ?? null);
  }

  /** @param order Is ascending, descending, or null for the original order. */
  sort(column, order) {
    for (const {header} of this.columns) header.removeAttribute('aria-sort');
    let rows = this.rows;
    if (order !== null) {
      column.header.setAttribute('aria-sort', order);
      const isTime = column.header.classList.contains('time');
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
   * Show only some runs.
   *
   * @param isInFilter Says it for the directory of a run, or null to show all.
   */
  filter(isInFilter) {
    this.isInFilter = isInFilter;
    this.update();
  }

  /** Show the rows that are in the filter of the page, and in the limits of all columns. */
  update() {
    const limited = this.columns.filter((column) => column.limit?.isActive());
    // The columns keep their widths, so that nothing moves while someone types
    const isFiltered = this.isInFilter !== null || limited.length > 0;
    const widths = this.columns.map(({header}) => header.getBoundingClientRect().width);
    this.columns.forEach(({header}, i) => {
      header.style.minWidth = isFiltered && widths[i] > 0 ? `${widths[i]}px` : '';
    });

    const isInLimits = (row) => limited.every((column) => column.limit.allows(row));
    for (const row of this.rows) {
      row.element.hidden = !(isInLimits(row) && (this.isInFilter?.(row.values.directory) ?? true));
    }
    for (const column of this.columns) column.header.classList.toggle('limited', limited.includes(column));
    if (this.count !== undefined) {
      const text = `${this.rows.filter(isInLimits).length} of ${this.rows.length} rows`;
      this.count.textContent = limited.length > 0 ? text : '';
      // Also those of hidden columns
      this.count.title = limited.map((column) => column.title).join(', ');
    }
    this.arrange();
    this.layout();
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

document.addEventListener('keydown', Menu.onKey);
document.addEventListener('pointerdown', Menu.onPointer, true);
document.addEventListener('wheel', Menu.onPointer, {capture: true, passive: true});
addEventListener('resize', () => Menu.close());

const TABLES =[...document.querySelectorAll('main table')].map((element, i) => new ReportTable(element, DATA.tables[i]));
const FILTER = new Filter(TABLES);
if (FILTER.runs.size > 1) document.querySelector('main section').before(FILTER.element);
