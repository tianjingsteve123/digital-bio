/**
 * StackBar: a few wholes split into the same parts, on one axis that starts at zero (wall time of
 * one FEP window per arm = set-up + dynamics + energy re-evaluation). The first part sits on the
 * baseline, so the first parts of all rows compare directly. A 2 px surface gap separates the
 * parts; no stroke is drawn around a mark. A part is labelled inside only when the text fits,
 * otherwise its tooltip (hover or keyboard focus) and the table view carry the number.
 */
import { isNum } from "@/lib/format";
import { linear } from "@/lib/scale";
import type { Num } from "@/lib/types";
import { TipRow, TipTitle, useTip } from "./Figure";

export interface StackPart {
  key: string;
  label: string;
  value: Num;
  color: string;
  /** colour of the label printed inside the part */
  ink: string;
}

export interface StackRow {
  key: string;
  label: string;
  parts: StackPart[];
}

interface Props {
  width: number;
  rows: StackRow[];
  xTitle: string;
  format: (value: number) => string;
  unit: string;
  /** what one whole is, for the tooltip: "of one OFF window" */
  whole?: (row: StackRow) => string;
  /** room for the row labels left of the bars, px */
  labelWidth?: number;
  /** print the name of a part inside it when it fits (off: only the tooltip and the legend name it) */
  inside?: boolean;
}

export function StackBar({ width, rows, xTitle, format, unit, whole, labelWidth = 44, inside = true }: Props) {
  const tip = useTip();
  const left = labelWidth;
  const right = 78;
  const top = 8;
  const rowH = 44;
  const bar = 22;
  const plotW = Math.max(60, width - left - right);
  const plotH = rows.length * rowH;
  const totals = rows.map((r) => r.parts.reduce((sum, p) => sum + (isNum(p.value) && p.value > 0 ? p.value : 0), 0));
  const sx = linear([0, Math.max(1e-9, ...totals)], [0, plotW], Math.max(2, Math.floor(plotW / 80)));
  const height = top + plotH + 36;
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none overflow-visible" role="group" aria-label={xTitle}>
      <g transform={`translate(${left},${top})`}>
        {sx.ticks.map((t) => (
          <g key={t} transform={`translate(${sx(t)},0)`}>
            <line y1={0} y2={plotH} stroke="var(--grid)" />
            <text className="axis-text" y={plotH + 16} textAnchor="middle">
              {format(t)}
            </text>
          </g>
        ))}
        <line x1={0} x2={0} y1={0} y2={plotH} stroke="var(--axis)" />
        <text className="axis-title" x={plotW} y={plotH + 32} textAnchor="end">
          {xTitle}
        </text>
        {rows.map((row, r) => {
          const y = r * rowH + (rowH - bar) / 2;
          const drawn = row.parts.filter((p) => isNum(p.value) && p.value > 0);
          let cursor = 0;
          return (
            <g key={row.key}>
              <text className="mark-label" x={-left + 2} y={y + bar / 2} dy="0.32em" style={{ fontWeight: 600, fill: "var(--ink)" }}>
                {row.label}
              </text>
              {drawn.map((part, p) => {
                const value = part.value as number;
                const x0 = sx(cursor);
                cursor += value;
                const last = p === drawn.length - 1;
                // every part but the last gives up 2 px at its end: the surface gap
                const w = Math.max(0.5, sx(cursor) - x0 - (last ? 0 : 2));
                const text = `${part.label} ${format(value)} ${unit}`;
                // about 6.4 px per character at 11.5 px semibold, plus padding on both sides
                const fits = inside && w > text.length * 6.4 + 14;
                const round = Math.min(4, w / 2);
                const content = (
                  <>
                    <TipTitle>{row.label}</TipTitle>
                    <TipRow color={part.color} value={`${format(value)} ${unit}`} label={part.label} />
                    <TipRow value={`${((value / (totals[r] || 1)) * 100).toFixed(1)} %`} label={whole ? whole(row) : `of the ${row.label} total`} />
                  </>
                );
                return (
                  <g
                    key={part.key}
                    tabIndex={0}
                    role="img"
                    aria-label={`${row.label}, ${text}`}
                    onPointerMove={(event) => tip.show(event.clientX, event.clientY, content)}
                    onPointerLeave={tip.hide}
                    onFocus={(event) => tip.showAt(event.currentTarget, content)}
                    onBlur={tip.hide}
                    className="seg outline-none"
                  >
                    {/* a generous hit area: the bar's full row height, gap included */}
                    <rect x={x0} y={r * rowH} width={w + (last ? 0 : 2)} height={rowH} fill="transparent" />
                    {/* square at the baseline, 4 px rounded at the data end of the last part */}
                    <path className="seg-shape" d={last ? `M${x0},${y}H${x0 + w - round}a${round},${round} 0 0 1 ${round},${round}V${y + bar - round}a${round},${round} 0 0 1 ${-round},${round}H${x0}Z` : `M${x0},${y}H${x0 + w}V${y + bar}H${x0}Z`} fill={part.color} />
                    {fits && (
                      <text x={x0 + 8} y={y + bar / 2} dy="0.34em" pointerEvents="none" style={{ fontSize: 11.5, fontWeight: 600, fill: part.ink, fontFamily: '"Archivo Variable", system-ui, sans-serif' }}>
                        {text}
                      </text>
                    )}
                  </g>
                );
              })}
              <text className="mark-value" x={sx(totals[r]) + 8} y={y + bar / 2} dy="0.32em">
                {format(totals[r])} {unit}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}
