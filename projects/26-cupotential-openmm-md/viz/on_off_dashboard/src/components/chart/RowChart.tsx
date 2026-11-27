/**
 * RowChart: one row per item, points on a shared (usually logarithmic) axis.
 *
 * Used as a dumbbell for OFF -> ON: on a log axis equal distances are equal ratios, so the length
 * of the connector IS the speedup, whatever the system size. A logarithmic axis is too coarse
 * to show the spread between the timed blocks of one arm, so an optional second panel zooms in:
 * every timed block as a dot, as a deviation from its arm's median, with the p05-p95 range
 * behind the dots.
 * Each row is one hover and focus target; its tooltip carries both arms.
 */
import { useEffect, useRef, useState } from "react";
import type { CSSProperties, ReactNode } from "react";

import { useLang } from "@/i18n";
import { isNum } from "@/lib/format";
import { extent, linear, log } from "@/lib/scale";
import type { Num } from "@/lib/types";
import { useTip } from "./Figure";
import { NoteGlyph, WarnGlyph } from "./marks";

export interface RowPoint {
  key: string;
  value: Num;
  color: string;
  /** "open": a larger ring without a fill, for a mark that may coincide with another one of the row */
  shape?: "dot" | "ring" | "open";
}

export interface SpreadLane {
  key: string;
  color: string;
  /** deviation of every timed block from the arm's median, in percent */
  deviations: number[];
  /** p05 and p95 as deviations from the median, in percent */
  low: Num;
  high: Num;
}

export interface ChartRow {
  id: string;
  label: string;
  sub?: string;
  points: RowPoint[];
  /** draw the connector between the first and the last point */
  connect?: boolean;
  /** direct label at the right edge: the one number the row is about */
  result?: string;
  resultSub?: string;
  spread?: SpreadLane[];
  /** shown instead of marks when the row has no data (skipped, refused, failed) */
  message?: string;
  /** data-quality flags of the row: a warning sign is drawn beside its result and named in its accessible label */
  flags?: string[];
  /** notes of the row (conditions the run records beside its numbers, not blemishes): a neutral note sign in front of the row's marks */
  notes?: string[];
  /** rows that follow each other under the same group get one heading line above the first of them */
  group?: string;
  tip?: ReactNode;
}

interface Props {
  width: number;
  rows: ChartRow[];
  xTitle: string;
  scale?: "log" | "linear";
  format: (value: number) => string;
  refLines?: { value: number; label: string }[];
  spreadTitle?: string;
  resultTitle?: string;
  rowHeight?: number;
  labelWidth?: number;
  /** linear scale: start the axis at zero, so that the distance of a mark from the left edge is its value */
  fromZero?: boolean;
  /** log scale: widen the axis to whole decades, so that the outermost marks have a tick on either side */
  decades?: boolean;
}

export function RowChart({ width, rows, xTitle, scale = "log", format, refLines = [], spreadTitle, resultTitle, rowHeight = 46, labelWidth = 168, fromZero = false, decades = false }: Props) {
  const tip = useTip();
  const { t: word } = useLang();
  // The connectors are drawn in full by default; the first time the chart scrolls into view they
  // replay as a stroke from OFF to ON. Nothing depends on the animation having run.
  const svgRef = useRef<SVGSVGElement>(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const element = svgRef.current;
    if (!element || typeof IntersectionObserver === "undefined") return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setSeen(true);
          observer.disconnect();
        }
      },
      { threshold: 0.25 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  const hasSpread = rows.some((r) => r.spread?.length) && width >= 760;
  const hasResult = rows.some((r) => r.result);
  const hasFlag = rows.some((r) => r.flags?.length);
  // the result column: the number, and room for a warning sign in front of it when a row is flagged
  const resultW = hasResult ? 104 + (hasFlag ? 18 : 0) : hasFlag ? 26 : 8;
  const spreadW = hasSpread ? Math.min(250, Math.round((width - labelWidth - resultW) * 0.3)) : 0;
  const gap = hasSpread ? 44 : 0;
  const left = Math.min(labelWidth, Math.round(width * 0.34));
  const mainW = Math.max(60, width - left - resultW - spreadW - gap - 12);
  const top = 26;
  // a heading line above the first row of every group
  const HEAD = 24;
  const offsets: number[] = [];
  const heads: { y: number; text: string }[] = [];
  let cursor = 0;
  rows.forEach((row, index) => {
    if (row.group && row.group !== rows[index - 1]?.group) {
      heads.push({ y: cursor, text: row.group });
      cursor += HEAD;
    }
    offsets.push(cursor);
    cursor += rowHeight;
  });
  const plotH = cursor;
  const height = top + plotH + 34;

  const values = rows.flatMap((r) => r.points.map((p) => p.value)).concat(refLines.map((l) => l.value));
  const found = extent(scale === "log" ? values.filter((v) => isNum(v) && v > 0) : values) ?? [1, 10];
  const domain: [number, number] =
    scale === "log" && decades ? [10 ** Math.floor(Math.log10(found[0]) + 1e-9), 10 ** Math.ceil(Math.log10(found[1]) - 1e-9)] : scale === "linear" && fromZero ? [Math.min(0, found[0]), found[1] * 1.08] : found;
  const sx = scale === "log" ? log(domain, [0, mainW], decades ? 0.03 : 0.1) : linear(domain, [0, mainW], Math.max(2, Math.floor(mainW / 80)));
  // a row lower than this has no room for a second line: the sub-label then follows the label on the same line
  const oneLine = rowHeight < 34;

  const spreadMax = Math.max(
    2,
    ...rows.flatMap((r) => (r.spread ?? []).flatMap((l) => [...l.deviations, l.low ?? 0, l.high ?? 0].map((v) => Math.abs(v)))),
  );
  const ss = linear([-spreadMax, spreadMax], [0, spreadW], 4);
  const spreadX = left + mainW + gap;

  return (
    <svg ref={svgRef} width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none overflow-visible" role="group" aria-label={xTitle}>
      {/* main panel: axis and grid */}
      <g transform={`translate(${left},${top})`}>
        <text className="axis-title" x={0} y={-12}>
          {xTitle}
        </text>
        {sx.ticks.map((t) => (
          <g key={t} transform={`translate(${sx(t)},0)`}>
            <line y1={0} y2={plotH} stroke="var(--grid)" />
            <text className="axis-text" y={plotH + 16} textAnchor="middle">
              {format(t)}
            </text>
          </g>
        ))}
        <line x1={0} x2={mainW} y1={plotH} y2={plotH} stroke="var(--axis)" />
        {refLines.map((line) => (
          <g key={line.label} transform={`translate(${sx(line.value)},0)`}>
            <line y1={-4} y2={plotH} stroke="var(--ink-3)" strokeWidth={1} />
            {/* the name stands right of its line, and left of it where the plot ends before the name does */}
            <text className="mark-label" x={sx(line.value) + line.label.length * 5.8 + 8 > mainW ? -5 : 5} y={-6} textAnchor={sx(line.value) + line.label.length * 5.8 + 8 > mainW ? "end" : "start"} style={{ fontSize: 11 }}>
              {line.label}
            </text>
          </g>
        ))}
      </g>

      {/* spread panel: axis and grid */}
      {hasSpread && (
        <g transform={`translate(${spreadX},${top})`}>
          <text className="axis-title" x={0} y={-12}>
            {spreadTitle}
          </text>
          {ss.ticks.map((t) => (
            <g key={t} transform={`translate(${ss(t)},0)`}>
              <line y1={0} y2={plotH} stroke={t === 0 ? "var(--axis)" : "var(--grid)"} />
              <text className="axis-text" y={plotH + 16} textAnchor="middle">
                {t > 0 ? `+${t}` : t === 0 ? word("中位数", "median") : `−${Math.abs(t)}`}
              </text>
            </g>
          ))}
          <line x1={0} x2={spreadW} y1={plotH} y2={plotH} stroke="var(--axis)" />
        </g>
      )}
      {hasResult && resultTitle && (
        <text className="axis-title" x={width - 2} y={top - 12} textAnchor="end">
          {resultTitle}
        </text>
      )}

      {heads.map((head) => (
        <g key={head.text} transform={`translate(0,${top + head.y})`}>
          <rect x={0} y={0} width={width} height={HEAD} fill="var(--surface-2)" />
          <line x1={0} x2={width} y1={0} y2={0} stroke="var(--rule)" />
          <text className="axis-title" x={2} y={HEAD / 2} dy="0.34em" style={{ fill: "var(--ink)", letterSpacing: "0.06em" }}>
            {head.text}
          </text>
        </g>
      ))}
      {rows.map((row, r) => {
        const y = top + offsets[r];
        const mid = rowHeight / 2;
        const drawn = row.points.filter((p) => isNum(p.value) && (scale !== "log" || (p.value as number) > 0));
        const first = drawn[0];
        const last = drawn.at(-1);
        const connectorLength = first && last ? Math.abs(sx(last.value as number) - sx(first.value as number)) : 0;
        const show = (event: { clientX: number; clientY: number }) => row.tip && tip.show(event.clientX, event.clientY, row.tip);
        return (
          <g
            key={row.id}
            transform={`translate(0,${y})`}
            tabIndex={row.tip ? 0 : undefined}
            role={row.tip ? "img" : undefined}
            aria-label={`${row.label}${row.result ? `: ${row.result}` : ""}${row.message ? `: ${row.message}` : ""}${row.flags?.length ? `. Data-quality flags: ${row.flags.join("; ")}` : ""}`}
            onPointerMove={show}
            onPointerLeave={tip.hide}
            onFocus={(event) => row.tip && tip.showAt(event.currentTarget, row.tip)}
            onBlur={tip.hide}
            className="group outline-none"
          >
            <rect x={0} y={1} width={width} height={rowHeight - 2} fill="var(--ink)" className="row-wash" />
            <rect x={1} y={2} width={width - 2} height={rowHeight - 4} className="row-focus" />
            {r > 0 && offsets[r] - offsets[r - 1] === rowHeight && <line x1={0} x2={width} y1={0} y2={0} stroke="var(--grid)" />}
            <text className="mark-label" x={2} y={mid - (row.sub && !oneLine ? 3 : -4)} style={{ fontWeight: 600, fill: "var(--ink)" }}>
              {row.label}
              {row.sub && oneLine && left >= 150 && (
                <tspan className="axis-text" dx={7} style={{ fontWeight: 400 }}>
                  {row.sub.replace(/ atoms$/, "")}
                </tspan>
              )}
            </text>
            {row.sub && !oneLine && (
              <text className="axis-text" x={2} y={mid + 12}>
                {row.sub}
              </text>
            )}
            {row.message ? (
              <text className="mark-label" x={left} y={mid + 4} style={{ fill: "var(--ink-3)", fontStyle: "italic" }}>
                {row.message.length > 96 ? `${row.message.slice(0, 95)}…` : row.message}
              </text>
            ) : (
              <g transform={`translate(${left},0)`}>
                {row.connect && first && last && connectorLength > 2 && (
                  <line
                    x1={sx(first.value as number)}
                    x2={sx(last.value as number)}
                    y1={mid}
                    y2={mid}
                    stroke="var(--ink-3)"
                    strokeWidth={2}
                    className={seen ? "draw" : undefined}
                    style={{ "--len": connectorLength, "--i": r } as CSSProperties}
                  />
                )}
                {drawn.map((p) =>
                  p.shape === "open" ? (
                    // an open ring around whatever it coincides with: both marks stay visible
                    <circle key={p.key} cx={sx(p.value as number)} cy={mid} r={8} fill="none" stroke={p.color} strokeWidth={2} />
                  ) : (
                    <circle
                      key={p.key}
                      cx={sx(p.value as number)}
                      cy={mid}
                      r={p.shape === "ring" ? 4.5 : 5.5}
                      fill={p.shape === "ring" ? "var(--surface)" : p.color}
                      stroke={p.shape === "ring" ? p.color : "var(--surface)"}
                      strokeWidth={2}
                    />
                  ),
                )}
              </g>
            )}
            {hasSpread && !row.message && (
              <g transform={`translate(${spreadX},0)`}>
                {(row.spread ?? []).map((lane, l, lanes) => {
                  const laneY = mid + (l - (lanes.length - 1) / 2) * 14;
                  return (
                    <g key={lane.key}>
                      {isNum(lane.low) && isNum(lane.high) && (
                        <line x1={ss(lane.low)} x2={ss(lane.high)} y1={laneY} y2={laneY} stroke={lane.color} strokeWidth={8} strokeLinecap="round" opacity={0.22} />
                      )}
                      {lane.deviations.map((d, i) => (
                        <circle key={i} cx={ss(d)} cy={laneY} r={2.6} fill={lane.color} opacity={0.8} />
                      ))}
                    </g>
                  );
                })}
              </g>
            )}
            {row.result && (
              <>
                <text className="mark-value" x={width - 2} y={mid - (row.resultSub && !oneLine ? 2 : -4)} textAnchor="end" style={{ fontSize: oneLine ? 13 : 15, fontWeight: 650 }}>
                  {row.result}
                </text>
                {row.resultSub && !oneLine && (
                  <text className="axis-text" x={width - 2} y={mid + 13} textAnchor="end">
                    {row.resultSub}
                  </text>
                )}
              </>
            )}
            {/* about 9.1 px per character of the 15 px mono result: the sign sits just in front of the number */}
            {row.notes && row.notes.length > 0 && !row.message && <NoteGlyph x={left - 12} y={mid} title={row.notes.join("; ")} />}
            {row.flags && row.flags.length > 0 && <WarnGlyph x={width - 2 - (row.result ? row.result.length * 9.1 + 12 : 8)} y={mid - (row.resultSub && !oneLine ? 7 : 1)} title={`Data-quality flags: ${row.flags.join("; ")}`} />}
          </g>
        );
      })}
    </svg>
  );
}
