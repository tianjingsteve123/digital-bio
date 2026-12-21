/** Small SVG marks shared by the charts: the data-quality warning sign, the note sign and the off-scale arrow. */

/**
 * The data-quality warning sign, centred on (x, y): a filled triangle with an exclamation mark,
 * so that it reads as a warning without its colour (status never rests on colour alone).
 * `title` becomes the accessible name and the native tooltip.
 */
export function WarnGlyph({ x, y, size = 13, title }: { x: number; y: number; size?: number; title?: string }) {
  const half = size / 2;
  return (
    <g transform={`translate(${x},${y})`} role={title ? "img" : undefined} aria-label={title} aria-hidden={title ? undefined : true}>
      {title && <title>{title}</title>}
      <path d={`M0,${-half}L${half},${half * 0.82}H${-half}Z`} fill="var(--warn)" stroke="var(--warn-ink)" strokeWidth={1} strokeLinejoin="round" />
      <path d={`M0,${-half * 0.34}V${half * 0.22}`} stroke="var(--on-warn)" strokeWidth={1.6} strokeLinecap="round" />
      <circle cx={0} cy={half * 0.52} r={0.95} fill="var(--on-warn)" />
    </g>
  );
}

/**
 * An arrow at the edge of a plot for a value that lies beyond the axis range: the tip touches the
 * edge at (x, y) and points out of the plot (up: the value is above the range).
 */
export function EdgeArrow({ x, y, up, color, hollow = false }: { x: number; y: number; up: boolean; color: string; hollow?: boolean }) {
  const d = up ? `M${x},${y}l5.5,9h-11Z` : `M${x},${y}l5.5,-9h-11Z`;
  return <path d={d} fill={hollow ? "var(--surface)" : color} stroke={hollow ? color : "var(--surface)"} strokeWidth={hollow ? 2 : 1.5} strokeLinejoin="round" />;
}

/**
 * The note sign, centred on (x, y): a ring with an "i". A note is a condition the run records
 * beside its numbers (the code "clock_mismatch": the recorded GPU core clocks of the two arms
 * differ), not a blemish of the measurement: the sign is neutral ink, never the warning yellow.
 */
export function NoteGlyph({ x, y, size = 12, title }: { x: number; y: number; size?: number; title?: string }) {
  const r = size / 2;
  return (
    <g transform={`translate(${x},${y})`} role={title ? "img" : undefined} aria-label={title} aria-hidden={title ? undefined : true}>
      {title && <title>{title}</title>}
      <circle r={r} fill="var(--surface)" stroke="var(--ink-3)" strokeWidth={1.2} />
      <path d={`M0,${-r * 0.12}V${r * 0.5}`} stroke="var(--ink-2)" strokeWidth={1.5} strokeLinecap="round" />
      <circle cx={0} cy={-r * 0.48} r={0.95} fill="var(--ink-2)" />
    </g>
  );
}
