/**
 * Heatmap: a square matrix on a one-hue sequential scale (more is darker in the light theme and
 * lighter in the dark one), with the value printed in a cell when it fits. Every cell is a
 * hover target; the Figure's table view carries the same numbers.
 */
import { fixed, isNum } from "@/lib/format";
import type { Num } from "@/lib/types";
import { TipRow, TipTitle, useTip } from "./Figure";

interface Props {
  width: number;
  matrix: Num[][];
  /** tick label of row / column i (the lambda value) */
  labels: string[];
  /** value that maps to the strong end of the scale; shared by matrices that are compared */
  max: number;
  title: string;
  /** colour of the key beside the title (the arm the matrix belongs to) */
  color?: string;
}

/** Fill for a position t in [0, 1] of the scale. */
function heat(t: number): string {
  return `color-mix(in oklab, var(--heat-hi) ${(Math.max(0, Math.min(1, t)) * 100).toFixed(1)}%, var(--heat-lo))`;
}

export function Heatmap({ width, matrix, labels, max, title, color }: Props) {
  const tip = useTip();
  const n = matrix.length;
  const left = 34;
  const top = 26;
  const size = Math.max(120, Math.min(width - left - 4, 420));
  const cell = size / Math.max(1, n);
  const every = cell < 22 ? 2 : 1;
  return (
    <svg width={left + size + 4} height={top + size + 32} viewBox={`0 0 ${left + size + 4} ${top + size + 32}`} className="chart block select-none" role="img" aria-label={`${title}: overlap matrix, ${n} by ${n} states`}>
      <g transform={`translate(${left},${top})`}>
        {color && <rect x={-left + 2} y={-20} width={10} height={10} rx={1} fill={color} />}
        <text className="mark-label" x={-left + (color ? 18 : 2)} y={-11} style={{ fontWeight: 600, fill: "var(--ink)" }}>
          {title}
        </text>
        {matrix.map((row, i) =>
          row.map((value, j) => {
            const v = isNum(value) ? value : null;
            const t = v === null || max <= 0 ? 0 : v / max;
            return (
              <g
                key={`${i}-${j}`}
                onPointerMove={(event) =>
                  tip.show(
                    event.clientX,
                    event.clientY,
                    <>
                      <TipTitle>{title}</TipTitle>
                      <TipRow value={v === null ? "n/a" : fixed(v, 3)} label={`overlap of state ${labels[i]} with state ${labels[j]}`} />
                    </>,
                  )
                }
                onPointerLeave={tip.hide}
              >
                {/* a 2 px surface gap separates the cells: no stroke is drawn around a mark */}
                <rect x={j * cell + 1} y={i * cell + 1} width={cell - 2} height={cell - 2} fill={v === null ? "var(--surface-2)" : heat(t)} />
                {cell >= 30 && v !== null && v >= 0.005 && (
                  <text
                    x={j * cell + cell / 2}
                    y={i * cell + cell / 2}
                    dy="0.34em"
                    textAnchor="middle"
                    className="axis-text"
                    style={{ fontSize: 11, fill: t > 0.5 ? "var(--heat-lo)" : "var(--ink)" }}
                  >
                    {fixed(v, 2).replace(/^0/, "")}
                  </text>
                )}
              </g>
            );
          }),
        )}
        {labels.map((label, i) =>
          i % every === 0 ? (
            <g key={label}>
              <text className="axis-text" x={-6} y={i * cell + cell / 2} dy="0.32em" textAnchor="end">
                {label}
              </text>
              <text className="axis-text" x={i * cell + cell / 2} y={size + 14} textAnchor="middle">
                {label}
              </text>
            </g>
          ) : null,
        )}
        <text className="axis-title" x={size} y={size + 29} textAnchor="end">
          lambda state
        </text>
      </g>
    </svg>
  );
}

/** Scale legend for the heatmaps: the ramp with its end values. */
export function HeatScale({ max, label }: { max: number; label: string }) {
  return (
    <div className="flex items-center gap-2 text-[11.5px] text-ink-2">
      <span className="label">{label}</span>
      <span className="num">0</span>
      <span className="h-2.5 w-36 border border-rule" style={{ background: "linear-gradient(to right, var(--heat-lo), var(--heat-hi))" }} />
      <span className="num">{fixed(max, 2)}</span>
    </div>
  );
}
