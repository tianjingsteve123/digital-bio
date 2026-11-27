/**
 * IntervalPlot: estimates with their uncertainty on one axis. Each row is a dot with a thick
 * bar for one standard error and a hairline for two. Optional neutral bands mark a reference
 * interval (for a difference: one and two combined standard errors around zero).
 */
import type { ReactNode } from "react";

import { isNum } from "@/lib/format";
import { extent, linear } from "@/lib/scale";
import type { Num } from "@/lib/types";
import { useTip } from "./Figure";

export interface IntervalRow {
  key: string;
  label: string;
  color: string;
  value: Num;
  sigma?: Num;
  /** direct label to the right of the plot */
  text: string;
  tip: ReactNode;
}

interface Props {
  width: number;
  rows: IntervalRow[];
  xTitle: string;
  format: (value: number) => string;
  /** reference intervals drawn behind the rows, widest first */
  bands?: { low: number; high: number }[];
  zeroLine?: boolean;
  /** force a domain symmetric around zero (differences) */
  symmetric?: boolean;
  /** reference values drawn as ink lines through all rows, named above the plot (the experiment) */
  refLines?: { value: number; label: string }[];
  /** room for the direct labels right of the plot, px */
  right?: number;
  rowHeight?: number;
}

export function IntervalPlot({ width, rows, xTitle, format, bands = [], zeroLine = false, symmetric = false, refLines = [], right = 132, rowHeight = 34 }: Props) {
  const tip = useTip();
  const left = 44;
  const top = refLines.length ? 30 : 22;
  const rowH = rowHeight;
  const plotW = Math.max(60, width - left - right);
  const plotH = rows.length * rowH;
  const reach = rows.flatMap((r) => (isNum(r.value) ? [r.value - 2 * (r.sigma ?? 0), r.value + 2 * (r.sigma ?? 0)] : []));
  let domain = extent([...reach, ...bands.flatMap((b) => [b.low, b.high]), ...refLines.map((line) => line.value), ...(zeroLine ? [0] : [])]) ?? [0, 1];
  const pad = (domain[1] - domain[0]) * 0.12 || 0.1;
  domain = [domain[0] - pad, domain[1] + pad];
  if (symmetric) {
    const m = Math.max(Math.abs(domain[0]), Math.abs(domain[1]));
    domain = [-m, m];
  }
  const sx = linear(domain, [0, plotW], Math.max(2, Math.floor(plotW / 70)), false);
  return (
    <svg width={width} height={top + plotH + 36} viewBox={`0 0 ${width} ${top + plotH + 36}`} className="chart block select-none overflow-visible" role="group" aria-label={xTitle}>
      <g transform={`translate(${left},${top})`}>
        {bands.map((band, i) => (
          <rect key={i} x={sx(band.low)} width={sx(band.high) - sx(band.low)} y={0} height={plotH} fill="var(--context)" />
        ))}
        {sx.ticks.map((t) => (
          <g key={t} transform={`translate(${sx(t)},0)`}>
            <line y1={0} y2={plotH} stroke={zeroLine && t === 0 ? "var(--ink-3)" : "var(--grid)"} />
            <text className="axis-text" y={plotH + 16} textAnchor="middle">
              {format(t)}
            </text>
          </g>
        ))}
        {zeroLine && !sx.ticks.includes(0) && <line x1={sx(0)} x2={sx(0)} y1={0} y2={plotH} stroke="var(--ink-3)" />}
        {refLines.map((line) => (
          <g key={line.label} transform={`translate(${sx(line.value)},0)`}>
            <line y1={-6} y2={plotH} stroke="var(--ink)" strokeWidth={1.5} />
            {/* the name stands on the side of its line that has the room */}
            <text className="mark-label" x={sx(line.value) > plotW * 0.6 ? -5 : 5} y={-10} textAnchor={sx(line.value) > plotW * 0.6 ? "end" : "start"} style={{ fontSize: 11, fontWeight: 600, fill: "var(--ink)" }}>
              {line.label}
            </text>
          </g>
        ))}
        <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
        <text className="axis-title" x={plotW} y={plotH + 32} textAnchor="end">
          {xTitle}
        </text>
        {rows.map((row, r) => {
          const y = r * rowH + rowH / 2;
          const sigma = row.sigma ?? 0;
          return (
            <g
              key={row.key}
              tabIndex={0}
              role="img"
              aria-label={`${row.label}: ${row.text}`}
              onPointerMove={(event) => tip.show(event.clientX, event.clientY, row.tip)}
              onPointerLeave={tip.hide}
              onFocus={(event) => tip.showAt(event.currentTarget, row.tip)}
              onBlur={tip.hide}
              className="group outline-none"
            >
              <rect x={-left} y={r * rowH + 1} width={width} height={rowH - 2} fill="var(--ink)" className="row-wash" />
              <rect x={-left + 1} y={r * rowH + 2} width={width - 2} height={rowH - 4} className="row-focus" />
              <text className="mark-label" x={-left + 2} y={y} dy="0.32em" style={{ fontWeight: 600, fill: "var(--ink)" }}>
                {row.label}
              </text>
              {isNum(row.value) && (
                <>
                  {sigma > 0 && <line x1={sx(row.value - 2 * sigma)} x2={sx(row.value + 2 * sigma)} y1={y} y2={y} stroke={row.color} strokeWidth={1.5} />}
                  {sigma > 0 && <line x1={sx(row.value - sigma)} x2={sx(row.value + sigma)} y1={y} y2={y} stroke={row.color} strokeWidth={7} strokeLinecap="round" opacity={0.38} />}
                  <circle cx={sx(row.value)} cy={y} r={5.5} fill={row.color} stroke="var(--surface)" strokeWidth={2} />
                </>
              )}
              <text className="mark-value" x={plotW + 12} y={y} dy="0.32em">
                {row.text}
              </text>
            </g>
          );
        })}
      </g>
    </svg>
  );
}
