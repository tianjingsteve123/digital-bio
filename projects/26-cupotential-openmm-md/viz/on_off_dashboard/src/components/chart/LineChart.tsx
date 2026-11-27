/**
 * LineChart: series over a continuous x axis (time, lambda, atom count) on one y axis.
 * Marks follow the dataviz rules: 2 px lines, markers with a surface ring, bands as a 12 % wash,
 * solid hairline grid. The pointer finds the x (a crosshair snaps to the nearest sample), one
 * tooltip lists every series, and the arrow keys move the crosshair when the plot has focus.
 *
 * Three things keep a chart honest when the data is not clean:
 *   - clampY fixes the y range: lines and bands are clipped to the plot and a point beyond the
 *     range becomes an arrow at the edge, so one wild value cannot flatten everything else;
 *   - a point can carry a data-quality flag, drawn as a warning sign above it;
 *   - xBands mark intervals of the x axis (the timed section of a GPU trace).
 */
import { useId, useMemo, useRef, useState } from "react";
import type { KeyboardEvent, PointerEvent, ReactNode } from "react";

import { fixed, isNum } from "@/lib/format";
import { extent, linear, log, nearestIndex, tickDecimals } from "@/lib/scale";
import type { Scale } from "@/lib/scale";
import type { Num } from "@/lib/types";
import { useTip } from "./Figure";
import { EdgeArrow, WarnGlyph } from "./marks";

export interface LineSeries {
  key: string;
  label: string;
  color: string;
  x: Num[];
  y: Num[];
  /** lower and upper edge of an uncertainty or range band, same length as y */
  lo?: Num[];
  hi?: Num[];
  marker?: "dot" | "ring" | "none";
  /** direct label at the last point */
  endLabel?: string;
  /** context series: thinner line, drawn first */
  dim?: boolean;
  /** marks only: the points of this series are not joined (systems that do not form a sequence) */
  noLine?: boolean;
  /** draw lo..hi as one vertical whisker per point instead of a band between the points (independent measurements) */
  whiskers?: boolean;
  /** data-quality flag of each point (same length as y): a point with a text gets a warning sign above it */
  warn?: (string | null | undefined)[];
  /** points drawn hollow, same length as y (a window sampled while the GPU was shared) */
  hollow?: (boolean | null | undefined)[];
}

/** An interval of the x axis, drawn as a wash over the plot with a bar along its top edge. */
export interface XBand {
  x0: number;
  x1: number;
  color: string;
}

export interface ContextBox {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
  label: string;
  /** used above the box when the label does not fit inside it */
  shortLabel?: string;
}

interface Props {
  width: number;
  height?: number;
  series: LineSeries[];
  xTitle: string;
  yTitle: string;
  xScale?: "linear" | "log";
  xDomain?: [number, number];
  yDomain?: [number, number];
  /** a prebuilt y scale (from yScaleFor); wins over yDomain */
  yScale?: Scale;
  /** start the y axis at zero (magnitudes); off for quantities with no meaningful zero */
  yZero?: boolean;
  xFormat?: (value: number) => string;
  yFormat?: (value: number) => string;
  xTicks?: number[];
  /** `side`: the end of the line its label stands at (left by default) */
  refLines?: { y: number; label?: string; side?: "left" | "right" }[];
  refBands?: { y0: number; y1: number; label?: string }[];
  boxes?: ContextBox[];
  xBands?: XBand[];
  /**
   * Keep the y axis at yDomain / yScale whatever the data holds: lines and bands are clipped to
   * the plot and a point beyond the range is drawn as an arrow at the edge. Its value stays
   * readable in the tooltip and in the table view.
   */
  clampY?: boolean;
  /** controlled crosshair position, for charts that hover together */
  hoverX?: number | null;
  onHover?: (x: number | null) => void;
  renderTip?: (x: number) => ReactNode;
  ariaLabel: string;
  marginRight?: number;
  /**
   * A chart in a small panel (a scene of the story): the two axis titles are not drawn (the panel
   * says what the axes are in its subtitle) and the margins shrink to what the tick labels need,
   * so the plot takes the height.
   */
  tight?: boolean;
}

const M = { top: 24, right: 14, bottom: 36, left: 50 };

/** Margins of the plot area inside the SVG, for neighbours that must line up with it. */
export const LINE_MARGIN = M;

/** The y scale a LineChart of this height builds for a domain: lets a neighbour share its axis. */
export function yScaleFor(domain: [number, number], height: number): Scale {
  const plotH = height - M.top - M.bottom;
  return linear(domain, [plotH, 0], Math.max(2, Math.floor(plotH / 36)));
}

/** Split a series into runs of consecutive finite points, so a missing sample leaves a gap. */
function segments(xs: Num[], ys: Num[]): [number, number][][] {
  const runs: [number, number][][] = [];
  let run: [number, number][] = [];
  for (let i = 0; i < Math.min(xs.length, ys.length); i++) {
    const x = xs[i];
    const y = ys[i];
    if (isNum(x) && isNum(y)) run.push([x, y]);
    else if (run.length) {
      runs.push(run);
      run = [];
    }
  }
  if (run.length) runs.push(run);
  return runs;
}

export function LineChart(props: Props) {
  const { width, height = 230, series, xTitle, yTitle, xScale = "linear", yZero = false, clampY = false, ariaLabel } = props;
  const tip = useTip();
  const clipId = useId();
  const svgRef = useRef<SVGSVGElement>(null);
  const [localHover, setLocalHover] = useState<number | null>(null);
  const hoverX = props.hoverX !== undefined ? props.hoverX : localHover;
  // an uncontrolled chart keeps its own crosshair and still reports the hovered x (a linked view outside the figure)
  const setHover = (x: number | null) => {
    setLocalHover(x);
    props.onHover?.(x);
  };

  const right = props.marginRight ?? (series.some((s) => s.endLabel) ? 46 : M.right);
  // each x band puts a bracket above the plot; the y title moves up by as much, so the two never meet
  const bandRoom = (props.xBands?.length ?? 0) * 5;
  const tight = props.tight === true;
  const top = (tight ? 8 : M.top) + bandRoom;
  const plotW = Math.max(40, width - M.left - right);
  const plotH = height - top - (tight ? 20 : M.bottom);

  const { sx, sy, xs } = useMemo(() => {
    const allX = series.flatMap((s) => s.x);
    const allY = series.flatMap((s) => [...s.y, ...(s.lo ?? []), ...(s.hi ?? [])]);
    for (const box of props.boxes ?? []) {
      allX.push(box.x0, box.x1);
      allY.push(box.y0, box.y1);
    }
    for (const line of props.refLines ?? []) allY.push(line.y);
    for (const band of props.refBands ?? []) allY.push(band.y0, band.y1);
    if (yZero) allY.push(0);
    const xd = props.xDomain ?? extent(allX) ?? [0, 1];
    const yd = props.yDomain ?? extent(allY) ?? [0, 1];
    const pad = yZero || props.yDomain ? 0 : (yd[1] - yd[0]) * 0.06;
    const scaleX = xScale === "log" ? log(xd, [0, plotW]) : linear(xd, [0, plotW], Math.max(2, Math.floor(plotW / 72)), false);
    const scaleY = props.yScale ?? linear([yd[0] - pad, yd[1] + pad], [plotH, 0], Math.max(2, Math.floor(plotH / 36)));
    const unique = Array.from(new Set(series.flatMap((s) => s.x).filter(isNum))).sort((a, b) => a - b);
    return { sx: scaleX, sy: scaleY, xs: unique };
  }, [series, plotW, plotH, xScale, yZero, props.xDomain, props.yDomain, props.yScale, props.boxes, props.refLines, props.refBands]);

  // without an explicit format, ticks print with exactly the decimals their step needs
  const xFormat = props.xFormat ?? ((v: number) => (xScale === "log" ? String(+v.toPrecision(6)) : fixed(v, tickDecimals(props.xTicks ?? sx.ticks))));
  const yFormat = props.yFormat ?? ((v: number) => fixed(v, tickDecimals(sy.ticks)));
  const xTicks = (props.xTicks ?? sx.ticks).filter((t) => t >= sx.domain[0] - 1e-12 && t <= sx.domain[1] + 1e-12);
  // a tight plot is small: at most three labelled y ticks (every other one of a longer set), so the labels never touch
  const yTicks = tight && sy.ticks.length > 3 ? sy.ticks.filter((_, i) => i % 2 === (sy.ticks.length % 2 === 0 ? 1 : 0)) : sy.ticks;

  /** Move the crosshair to data x and put the tooltip beside it. */
  function hoverAt(x: number, clientX?: number, clientY?: number) {
    setHover(x);
    if (!props.renderTip || !svgRef.current) return;
    const box = svgRef.current.getBoundingClientRect();
    // the chart can be magnified on screen (the presenter's stage): its own pixels times `zoom` are screen pixels
    const zoom = width > 0 ? box.width / width : 1;
    tip.show(clientX ?? box.left + (M.left + sx(x)) * zoom, clientY ?? box.top + (top + plotH * 0.3) * zoom, props.renderTip(x));
  }
  function onPointerMove(event: PointerEvent<SVGRectElement>) {
    if (!svgRef.current || !xs.length) return;
    const box = svgRef.current.getBoundingClientRect();
    const zoom = width > 0 ? box.width / width : 1;
    const index = nearestIndex(xs, sx.invert((event.clientX - box.left) / zoom - M.left));
    if (index >= 0) hoverAt(xs[index], event.clientX, event.clientY);
  }
  function leave() {
    setHover(null);
    tip.hide();
  }
  function onKeyDown(event: KeyboardEvent<SVGSVGElement>) {
    if (!xs.length || (event.key !== "ArrowLeft" && event.key !== "ArrowRight" && event.key !== "Escape")) return;
    event.preventDefault();
    if (event.key === "Escape") return leave();
    const current = hoverX == null ? -1 : nearestIndex(xs, hoverX);
    const next = event.key === "ArrowRight" ? Math.min(xs.length - 1, current + 1) : Math.max(0, current < 0 ? 0 : current - 1);
    hoverAt(xs[next]);
  }

  const ordered = [...series].sort((a, b) => Number(b.dim ?? false) - Number(a.dim ?? false));
  const ends = series
    .filter((s) => s.endLabel)
    .map((s) => {
      const run = segments(s.x, s.y).at(-1);
      const last = run?.at(-1);
      return last ? { key: s.key, label: s.endLabel as string, x: sx(last[0]), y: sy(last[1]) } : null;
    })
    .filter((e): e is { key: string; label: string; x: number; y: number } => e !== null);
  // end labels are only drawn while they do not collide; otherwise the legend carries the names
  const endsClear = ends.every((a, i) => ends.every((b, j) => i === j || Math.abs(a.y - b.y) >= 13));

  // with clampY a value beyond the axis range is drawn at the edge it left through
  const [yLow, yHigh] = [Math.min(...sy.domain), Math.max(...sy.domain)];
  const beyond = (y: number): "above" | "below" | null => (!clampY ? null : y > yHigh ? "above" : y < yLow ? "below" : null);

  return (
    <svg
      ref={svgRef}
      width={width}
      height={height}
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`${ariaLabel}. Use the left and right arrow keys to read values.`}
      tabIndex={0}
      onKeyDown={onKeyDown}
      onFocus={() => hoverX == null && xs.length > 0 && hoverAt(xs[0])}
      onBlur={leave}
      className="chart block select-none overflow-visible"
    >
      {clampY && (
        <defs>
          <clipPath id={clipId}>
            <rect x={0} y={0} width={plotW} height={plotH} />
          </clipPath>
        </defs>
      )}
      <g transform={`translate(${M.left},${top})`}>
        {!tight && (
          <text className="axis-title" x={-M.left + 2} y={-12 - bandRoom}>
            {yTitle}
          </text>
        )}
        {yTicks.map((t) => (
          <g key={`y${t}`}>
            <line x1={0} x2={plotW} y1={sy(t)} y2={sy(t)} stroke="var(--grid)" />
            <text className="axis-text" x={-8} y={sy(t)} dy="0.32em" textAnchor="end">
              {yFormat(t)}
            </text>
          </g>
        ))}
        <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
        {xTicks.map((t) => (
          <g key={`x${t}`} transform={`translate(${sx(t)},${plotH})`}>
            <line y2={4} stroke="var(--axis)" />
            <text className="axis-text" y={16} textAnchor="middle">
              {xFormat(t)}
            </text>
          </g>
        ))}
        {!tight && (
          <text className="axis-title" x={plotW} y={plotH + 32} textAnchor="end">
            {xTitle}
          </text>
        )}

        {(props.boxes ?? []).map((box) => {
          const x0 = sx(box.x0);
          const x1 = sx(box.x1);
          const y0 = sy(box.y1);
          const y1 = sy(box.y0);
          return (
            <g key={box.label}>
              <rect x={x0} y={y0} width={x1 - x0} height={y1 - y0} fill="var(--context)" stroke="var(--context-edge)" strokeWidth={1} />
              {/* about 5.6 px per character at 11 px: inside the box when it fits both ways, else a short label above it */}
              {box.label.length * 5.6 + 12 <= x1 - x0 && y1 - y0 >= 24 ? (
                <text className="mark-label" x={x1 - 6} y={y0 + 14} textAnchor="end" style={{ fontSize: 11 }}>
                  {box.label}
                </text>
              ) : (
                <text className="mark-label" x={Math.min(plotW, x1)} y={y0 - 5} textAnchor="end" style={{ fontSize: 11 }}>
                  {box.shortLabel ?? box.label}
                </text>
              )}
            </g>
          );
        })}
        {(props.xBands ?? []).map((band, i) => {
          const x0 = Math.max(0, Math.min(plotW, sx(band.x0)));
          const x1 = Math.max(0, Math.min(plotW, sx(band.x1)));
          if (!(x1 > x0)) return null;
          // one bar per band along the top edge, stacked, so that overlapping intervals stay apart
          const barY = -3 - i * 5;
          return (
            <g key={`xb${i}`}>
              <rect x={x0} width={x1 - x0} y={0} height={plotH} fill={band.color} opacity={0.07} />
              <path d={`M${x0},${barY + 3}V${barY}H${x1}V${barY + 3}`} fill="none" stroke={band.color} strokeWidth={2} strokeLinejoin="round" />
            </g>
          );
        })}
        {(props.refBands ?? []).map((band, i) => (
          <g key={`b${i}`}>
            <rect x={0} width={plotW} y={sy(band.y1)} height={Math.max(1, sy(band.y0) - sy(band.y1))} fill="var(--context)" />
            {band.label && (
              <text className="mark-label" x={plotW - 4} y={sy(band.y1) - 4} textAnchor="end" style={{ fontSize: 11 }}>
                {band.label}
              </text>
            )}
          </g>
        ))}
        {(props.refLines ?? []).map((line, i) => (
          <line key={`r${i}`} x1={0} x2={plotW} y1={sy(line.y)} y2={sy(line.y)} stroke="var(--ink-3)" strokeWidth={1} />
        ))}

        {ordered.map((s) => {
          const band =
            s.lo && s.hi && !s.whiskers
              ? segments(
                  s.x,
                  s.x.map((_, i) => (isNum(s.lo?.[i]) && isNum(s.hi?.[i]) ? i : null)),
                ).map((run) => {
                  const upper = run.map(([x, i]) => `${sx(x)},${sy(s.hi?.[i] as number)}`);
                  const lower = run.map(([x, i]) => `${sx(x)},${sy(s.lo?.[i] as number)}`).reverse();
                  return `M${upper.join("L")}L${lower.join("L")}Z`;
                })
              : [];
          return (
            <g key={s.key}>
              <g clipPath={clampY ? `url(#${clipId})` : undefined}>
                {band.map((d, i) => (
                  <path key={i} d={d} fill={s.color} opacity={s.dim ? 0.08 : 0.14} />
                ))}
                {s.whiskers &&
                  s.x.map((x, i) => {
                    const [lo, hi] = [s.lo?.[i], s.hi?.[i]];
                    return isNum(x) && isNum(lo) && isNum(hi) ? <line key={`w${i}`} x1={sx(x)} x2={sx(x)} y1={sy(lo)} y2={sy(hi)} stroke={s.color} strokeWidth={7} strokeLinecap="round" opacity={s.dim ? 0.14 : 0.2} /> : null;
                  })}
                {(s.noLine ? [] : segments(s.x, s.y)).map((run, i) => (
                  <path
                    key={i}
                    d={`M${run.map(([x, y]) => `${sx(x)},${sy(y)}`).join("L")}`}
                    fill="none"
                    stroke={s.color}
                    strokeWidth={s.dim ? 1.5 : 2}
                    strokeLinejoin="round"
                    strokeLinecap="round"
                  />
                ))}
              </g>
              {s.marker &&
                s.marker !== "none" &&
                s.x.map((x, i) => {
                  const y = s.y[i];
                  if (!isNum(x) || !isNum(y)) return null;
                  const ring = s.marker === "ring" || s.hollow?.[i] === true;
                  const out = beyond(y);
                  // arrows of different series stand side by side, so that two values that left through the same edge at the same x both show
                  const shift = (series.indexOf(s) - (series.length - 1) / 2) * 11;
                  if (out) return <EdgeArrow key={i} x={sx(x) + shift} y={out === "above" ? 0 : plotH} up={out === "above"} color={s.color} hollow={ring} />;
                  return <circle key={i} cx={sx(x)} cy={sy(y)} r={ring ? 3.5 : 4} fill={ring ? "var(--surface)" : s.color} stroke={ring ? s.color : "var(--surface)"} strokeWidth={2} />;
                })}
              {s.warn?.map((text, i) => {
                const x = s.x[i];
                const y = s.y[i];
                return text && isNum(x) && isNum(y) && !beyond(y) ? <WarnGlyph key={`w${i}`} x={sx(x)} y={sy(y) - 15} /> : null;
              })}
            </g>
          );
        })}
        {/* the names of the reference lines: above their line, on top of the data, with a halo in the colour of the surface */}
        {(props.refLines ?? []).map((line, i) =>
          line.label ? (
            <text
              key={`rl${i}`}
              className="mark-label"
              x={line.side === "right" ? plotW - 4 : 4}
              y={sy(line.y) - 6}
              textAnchor={line.side === "right" ? "end" : "start"}
              style={{ fontSize: 11, paintOrder: "stroke", stroke: "var(--surface)", strokeWidth: 4, strokeLinejoin: "round" }}
            >
              {line.label}
            </text>
          ) : null,
        )}
        {endsClear &&
          ends.map((end) => (
            <text key={end.key} className="mark-label" x={end.x + 9} y={end.y} dy="0.32em" style={{ fontWeight: 600 }}>
              {end.label}
            </text>
          ))}

        {hoverX != null && hoverX >= sx.domain[0] && hoverX <= sx.domain[1] && (
          <g pointerEvents="none">
            <line x1={sx(hoverX)} x2={sx(hoverX)} y1={0} y2={plotH} stroke="var(--ink-2)" strokeWidth={1} />
            {series.map((s) => {
              const i = nearestIndex(s.x, hoverX);
              const y = i >= 0 ? s.y[i] : null;
              const x = i >= 0 ? s.x[i] : null;
              // a value beyond a clamped axis already has its arrow at the edge
              return isNum(y) && isNum(x) && !beyond(y) ? <circle key={s.key} cx={sx(x)} cy={sy(y)} r={4.5} fill={s.color} stroke="var(--surface)" strokeWidth={2} /> : null;
            })}
          </g>
        )}
        <rect x={0} y={0} width={plotW} height={plotH} fill="transparent" onPointerMove={onPointerMove} onPointerLeave={leave} />
      </g>
    </svg>
  );
}
