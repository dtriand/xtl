# Assets

- `logos/`: the logo in high resolution
- `icons/`: the drawings of the icons, one pixel per dot, and `icons.json`, which says how each is colored and used
- `colors.json`: the colors of the light and dark themes, the same as in `src/xtl/assets/web/report.css`

After a change, run `just assets`, look at `preview.png`, and commit the finished icons in `src/xtl/assets/web/icons/` too.

## Modes

- `tint`: draw in grays. Middle gray (128) becomes `color`; use 83 for shadows and 198 for highlights
- `swap`: draw in black and red, which become the text color (`ink`) and the accent (`acc`)
- `copy`: draw in the final colors, only for logos

`name.light.png` or `name.dark.png` is used instead of `name.png` for its theme.

## Rules

- 12 × 12 dots, shown at 24, 36 or 48 px. Others, *e.g.* small signs in text, have their size in `grid`
- No partly transparent dots. Lines and the gaps between parts are 1 dot wide
- One object, seen from the front, with light from the upper left. No letters or numbers
- Green, orange and red are only for statuses, which should also differ in shape
- In `swap`, the accent is for the one part that carries the meaning
- Names are lowercase with hyphens, and say what is drawn. Sets share their first word, *e.g.* `status-failed`
