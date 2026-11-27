/**
 * The small charts under the 3D view. Each is an SVG sized to its box with a title, a live
 * read-out and one job: a few series over a shared x axis (simulated time, lambda, timed block).
 *
 * A chart is driven from outside without a render: `reveal` draws every series only up to an x
 * value (the playhead of that series), `cursor` moves a vertical rule, `readout` sets the text
 * beside the title. Hovering shows a crosshair and the values at the nearest sample instead.
 *
 * A chart fills the box its row gives it (the row's height follows the window: src/index.css), and
 * nothing is printed where it can be cut or struck through: the read-out wraps to two lines, and
 * what a reference line or band means is said in the read-out, not inside the plot.
 * Series colours are the arm colours of the page; values and labels wear ink, never the series
 * colour, and identity never rests on colour alone (the legend above the row of charts names the
 * arms, the read-out names them again).
 */
import { forwardRef, useCallback, useId, useImperativeHandle, useLayoutEffect, useMemo, useRef, useState } from "react";

import { fixed, isNum } from "@/lib/format";
import { tickDecimals } from "@/lib/scale";

import { Quoted } from "@/sections/kit";
import { useBox } from "./ui";

export interface MiniSeries {
  key: string;
  label: string;
  color: string;
  x: number[];
  y: (number | null | undefined)[];
  /** half-width of a band around y (a standard error), same length as y */
  err?: (number | null | undefined)[];
  kind?: "line" | "points" | "line-points";
  /** draw the line dashed: a second series of the same arm (the reverse curve beside the forward one) */
  dash?: boolean;
}

export interface MiniRef {
  /** a horizontal reference line at y, or a band from y to y2 */
  y: number;
  y2?: number;
  label: string;
}

export interface MiniChartHandle {
  /** draw each series up to this x (keyed by series key); null shows everything */
  reveal: (limits: Record<string, number> | null) => void;
  cursor: (x: number | null) => void;
  readout: (text: string) => void;
}

export interface MiniChartProps {
  title: string;
  /** what the tooltip of the title adds to it: how to read the chart, in a sentence */
  hint?: string;
  /**
   * What the read-out says when nothing drives it. Several texts, the fullest first: the first one
   * that fits the two lines of the read-out together with the words of the reference marks is
   * shown (a narrow window drops the standard errors before it cuts a line); the fullest one stays
   * in the tooltip. Inside a text a no-break space keeps a number with its sign or unit.
   */
  idle?: string | string[];
  series: MiniSeries[];
  xDomain?: [number, number];
  yDomain?: [number, number];
  /** include zero in the y axis */
  fromZero?: boolean;
  xTitle: string;
  xDigits?: number;
  /** the tick labels of the x axis, when they are not plain numbers with xDigits decimals (a residue number has no thousands separator) */
  xTick?: (x: number) => string;
  yDigits?: number;
  refs?: MiniRef[];
  /** x positions of thin vertical separators (between repeats) */
  separators?: number[];
  /** called with the x of the hovered sample, null when the pointer leaves */
  onHoverX?: (x: number | null) => void;
  /** the label of a hovered sample's x in the read-out: "t = 37 ps", "λ 0.50" */
  xLabel?: (x: number) => string;
  /** an empty chart says why */
  empty?: string;
  /** the height of the plot; without it the chart takes what its box leaves under the heading */
  height?: number;
}

/**
 * About `count` round tick values covering [min, max], and never fewer than two inside the domain:
 * with one tick an axis shows where zero is and nothing about the size of what is plotted, so the
 * step is halved until at least two ticks fall inside.
 */
export function ticks(min: number, max: number, count = 4, /** an axis of things that are counted (blocks, repeats): whole numbers only */ whole = false): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, count);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  let step = (whole ? [1, 2, 5, 10] : [1, 2, 2.5, 5, 10]).map((m) => m * magnitude).find((s) => s >= raw && (!whole || s >= 1)) ?? (whole ? Math.max(1, Math.ceil(raw)) : raw);
  const at = (size: number): number[] => {
    const out: number[] = [];
    for (let value = Math.ceil(min / size - 1e-9) * size; value <= max + size * 1e-9; value += size) out.push(Number(value.toPrecision(12)));
    return out;
  };
  let out = at(step);
  for (let i = 0; i < 6 && out.length < 2; i++) {
    if (whole && step <= 1) break;
    step = whole ? Math.max(1, Math.floor(step / 2)) : step / 2;
    out = at(step);
  }
  return out;
}

/**
 * The least margins of the plot; the left and the right one grow with the labels they have to hold
 * (see `scales` in MiniChart). The top one holds the upper half of a tick label that stands at the
 * very top of the y axis.
 */
const M = { top: 8, right: 10, bottom: 20, left: 40 };
/** The advance of one character of the axis face (.axis-text: Chivo Mono at 11.5 px) and of a CJK character in it, px. */
const AXIS_CHAR = 6.9;
const AXIS_CJK = 11.5;
/** How wide a label of an axis is drawn: the face is monospaced, so the width follows from the characters. */
export const axisTextWidth = (label: string): number => [...label].reduce((sum, ch) => sum + (ch.charCodeAt(0) > 0x2e7f ? AXIS_CJK : AXIS_CHAR), 0);
/** The height of a chart's heading: the title and a read-out of up to two lines (.mini-head in src/index.css). */
const HEAD = 46;
/** The advance of one character of the read-out face (.mini-readout: Chivo Mono at 11 px) and of a CJK character in it, px. */
const READOUT_CHAR = 6.6;
const READOUT_CJK = 11;

/**
 * How many lines a read-out takes at `width` px: words are filled into lines as the browser does
 * it (a break at every space, none at a no-break space; a word longer than a line is broken).
 */
export function readoutLines(text: string, width: number): number {
  const room = Math.max(READOUT_CHAR, width - 1);
  const wide = (word: string) => [...word].reduce((sum, ch) => sum + (ch.charCodeAt(0) > 0x2e7f ? READOUT_CJK : READOUT_CHAR), 0);
  let lines = 1;
  let used = 0;
  for (const word of text.split(" ").filter(Boolean)) {
    const w = wide(word);
    if (used > 0 && used + READOUT_CHAR + w <= room) {
      used += READOUT_CHAR + w;
      continue;
    }
    if (used > 0) lines++;
    // a word that is wider than a line runs over as many lines as it needs
    lines += Math.max(0, Math.ceil(w / room) - 1);
    used = w > room ? w % room || room : w;
  }
  return lines;
}

export const MiniChart = forwardRef<MiniChartHandle, MiniChartProps>(function MiniChart(
  { title, hint, idle, series, xDomain, yDomain, fromZero = false, xTitle, xDigits, xTick, yDigits, refs = [], separators = [], onHoverX, xLabel, empty, height: fixedHeight },
  ref,
) {
  const [boxRef, box] = useBox<HTMLDivElement>();
  // the plot takes what the box leaves under the heading (HEAD: one line of title, two of read-out)
  const height = fixedHeight ?? Math.max(64, Math.floor(box.height) - HEAD);
  const clipBase = useId();
  const [hover, setHover] = useState<number | null>(null);
  const clips = useRef<Record<string, SVGRectElement | null>>({});
  const heads = useRef<Record<string, SVGCircleElement | null>>({});
  const cursorLine = useRef<SVGLineElement>(null);
  const live = useRef<HTMLSpanElement>(null);
  const limits = useRef<Record<string, number> | null>(null);

  const width = box.width;
  const plotH = Math.max(20, height - M.top - M.bottom);

  /**
   * Domains, ticks and margins in one step, because they depend on each other: the y ticks need the
   * height only, their labels set the left margin (a potential energy of six digits is wider than
   * the least margin), the plot width that is left sets the x ticks, and the labels of the first
   * and the last x tick must clear the title of the x axis and the right edge of the drawing. No
   * label is ever drawn outside the svg, where it would be cut.
   */
  const scales = useMemo(() => {
    const xs = series.flatMap((s) => s.x).filter(isNum);
    const ys: number[] = [];
    for (const s of series) {
      s.y.forEach((value, i) => {
        if (!isNum(value)) return;
        const e = s.err?.[i];
        ys.push(isNum(e) ? value - e : value, isNum(e) ? value + e : value);
      });
    }
    for (const r of refs) ys.push(r.y, ...(isNum(r.y2) ? [r.y2] : []));
    if (!xs.length || !ys.length) return null;
    const xd = xDomain ?? [Math.min(...xs), Math.max(...xs)];
    let yd = yDomain ?? [Math.min(...ys), Math.max(...ys)];
    if (!yDomain) {
      if (fromZero) yd = [Math.min(0, yd[0]), Math.max(0, yd[1])];
      const pad = (yd[1] - yd[0]) * 0.08 || Math.abs(yd[0]) * 0.05 || 1;
      yd = [fromZero && yd[0] === 0 ? 0 : yd[0] - pad, yd[1] + pad];
    }
    const yt = ticks(yd[0], yd[1], Math.max(2, Math.floor(plotH / 26)));
    // a tick label never rounds its tick away: a step of 0.25 is printed with two decimals whatever the read-out uses
    const yTickDigits = Math.max(yDigits ?? tickDecimals(yt), tickDecimals(yt));
    const yLabel = (tick: number) => fixed(tick, yTickDigits);
    let left = Math.max(M.left, Math.ceil(8 + Math.max(...yt.map((tick) => axisTextWidth(yLabel(tick))))));
    let right = M.right;
    const across = (l: number, r: number) => {
      const plotW = Math.max(20, width - l - r);
      const xt = ticks(xd[0], xd[1], Math.max(2, Math.floor(plotW / 64)), xDigits === 0);
      const xTickDigits = Math.max(xDigits ?? tickDecimals(xt), tickDecimals(xt));
      const xLabelOf = (tick: number) => (xTick ? xTick(tick) : fixed(tick, xTickDigits));
      const sx = (value: number) => ((value - xd[0]) / (xd[1] - xd[0] || 1)) * plotW;
      return { plotW, xt, xTickDigits, xLabelOf, sx };
    };
    // twice: a wider margin narrows the plot, which can change the ticks and with them the labels
    for (let pass = 0; pass < 2; pass++) {
      const { plotW, xt, xLabelOf, sx } = across(left, right);
      if (!xt.length) break;
      const [first, last] = [xt[0], xt[xt.length - 1]];
      // the title of the x axis stands in the lower left corner: the first tick label starts 5 px after it at the earliest
      const titleEnd = 1 + axisTextWidth(xTitle) + 5;
      const firstStart = left + sx(first) - axisTextWidth(xLabelOf(first)) / 2;
      if (firstStart < titleEnd) left += Math.ceil(titleEnd - firstStart);
      const lastEnd = sx(last) + axisTextWidth(xLabelOf(last)) / 2 + 2;
      if (lastEnd > plotW + right) right += Math.ceil(lastEnd - plotW - right);
    }
    const { plotW, xt, xTickDigits, xLabelOf, sx } = across(left, right);
    const sy = (value: number) => plotH - ((value - yd[0]) / (yd[1] - yd[0] || 1)) * plotH;
    return { xd, yd, xt, yt, sx, sy, left, right, plotW, yLabel, xLabelOf, xTickDigits };
  }, [series, refs, xDomain, yDomain, fromZero, width, plotH, xDigits, yDigits, xTitle, xTick]);
  const plotW = scales?.plotW ?? Math.max(20, width - M.left - M.right);

  const reveal = useCallback(
    (next: Record<string, number> | null) => {
        limits.current = next;
        if (!scales) return;
        for (const s of series) {
          const limit = next?.[s.key];
          const rect = clips.current[s.key];
          // 5 px beyond the playhead, so that the marker of the newest sample is not cut in half
          rect?.setAttribute("width", String(limit === undefined ? plotW + 12 : Math.max(0, scales.sx(limit) + 5)));
          const head = heads.current[s.key];
          if (!head) continue;
          let last = -1;
          if (limit !== undefined) for (let i = 0; i < s.x.length; i++) if (s.x[i] <= limit + 1e-9 && isNum(s.y[i])) last = i;
          if (last < 0) head.setAttribute("opacity", "0");
          else {
            head.setAttribute("opacity", "1");
            head.setAttribute("cx", String(scales.sx(s.x[last])));
            head.setAttribute("cy", String(scales.sy(s.y[last] as number)));
          }
        }
    },
    [scales, series, plotW],
  );
  // a new size or new data: the playheads are put back where they were, before the browser paints
  useLayoutEffect(() => {
    if (limits.current) reveal(limits.current);
  });

  useImperativeHandle(
    ref,
    () => ({
      reveal,
      cursor: (x) => {
        const line = cursorLine.current;
        if (!line || !scales) return;
        if (x === null) line.setAttribute("opacity", "0");
        else {
          line.setAttribute("opacity", "1");
          line.setAttribute("x1", String(scales.sx(x)));
          line.setAttribute("x2", String(scales.sx(x)));
        }
      },
      readout: (text) => {
        if (live.current) live.current.textContent = text;
      },
    }),
    [scales, reveal],
  );

  const nearest = (s: MiniSeries, x: number): number => {
    let best = -1;
    let distance = Infinity;
    for (let i = 0; i < s.x.length; i++) {
      if (!isNum(s.y[i])) continue;
      const d = Math.abs(s.x[i] - x);
      if (d < distance) {
        distance = d;
        best = i;
      }
    }
    return best;
  };

  const yd = yDigits ?? (scales ? tickDecimals(scales.yt) : 1);
  const xdg = xDigits ?? (scales ? tickDecimals(scales.xt) : 0);
  const hoverText =
    hover !== null && scales
      ? `${xLabel ? xLabel(hover) : fixed(hover, xdg)} · ${series
          .map((s) => {
            const i = nearest(s, hover);
            return `${s.label} ${i >= 0 ? fixed(s.y[i] as number, yd + 1) : "n/a"}`;
          })
          .join(" · ")}`
      : null;

  // what the reference marks mean stands in the read-out: inside the plot a label is struck through by the data or cut at the edge
  const refWords = refs.map((r) => r.label).filter(Boolean);
  // the glyph of a mark stays with the first word of its meaning (a no-break space)
  const marks = refWords.map((label) => `${refs.find((r) => r.label === label && isNum(r.y2)) ? "▒" : "┄"} ${label}`);
  // the fullest text that fits the two lines of the read-out; the fullest of all in the tooltip
  const idleTexts = (Array.isArray(idle) ? idle : [idle]).map((text) => [text, ...marks].filter(Boolean).join(" · "));
  const idleText = (width > 0 ? idleTexts.find((text) => readoutLines(text, width) <= 2) : undefined) ?? idleTexts[width > 0 ? idleTexts.length - 1 : 0] ?? "";
  return (
    <div className={`mini ${fixedHeight === undefined ? "mini-fill" : ""}`} ref={boxRef}>
      <div className="mini-head">
        <span className="mini-title" title={hint ? `${title}. ${hint}` : title}>
          {title}
        </span>
        <span className="mini-readout" aria-live="off" title={hoverText ?? idleTexts[0] ?? ""}>
          {hoverText ?? null}
          <span ref={live} style={{ display: hoverText ? "none" : undefined }}>
            {idleText}
          </span>
        </span>
      </div>
      {width > 0 && !scales && <div className="mini-empty" style={{ height }}>{empty ?? "n/a"}</div>}
      {width > 0 && scales && (
        <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none" role="img" aria-label={`${title}; ${xTitle}`}>
          <g transform={`translate(${scales.left},${M.top})`}>
            {scales.yt.map((tick) => (
              <g key={tick}>
                <line x1={0} x2={plotW} y1={scales.sy(tick)} y2={scales.sy(tick)} stroke="var(--grid)" />
                <text className="axis-text" x={-6} y={scales.sy(tick)} dy="0.32em" textAnchor="end" data-tick={tick}>
                  {scales.yLabel(tick)}
                </text>
              </g>
            ))}
            {refs.map((r) =>
              isNum(r.y2) ? (
                <rect key={r.label} x={0} width={plotW} y={scales.sy(Math.max(r.y, r.y2))} height={Math.abs(scales.sy(r.y) - scales.sy(r.y2))} fill="var(--context)" />
              ) : (
                <line key={r.label} x1={0} x2={plotW} y1={scales.sy(r.y)} y2={scales.sy(r.y)} stroke="var(--ink-3)" strokeDasharray="3 3" />
              ),
            )}
            {separators.map((x) => (
              <line key={x} x1={scales.sx(x)} x2={scales.sx(x)} y1={0} y2={plotH} stroke="var(--axis)" strokeDasharray="1 3" />
            ))}
            <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
            {scales.xt.map((tick) => (
              <text key={tick} className="axis-text" x={scales.sx(tick)} y={plotH + 13} textAnchor="middle" data-tick={xTick ? undefined : tick}>
                {scales.xLabelOf(tick)}
              </text>
            ))}
            {/* the unit of the x axis sits in the corner under the y labels, where no tick label can collide with it */}
            <text className="axis-text" x={-scales.left + 1} y={plotH + 13} style={{ fill: "var(--ink-2)" }} data-x-title>
              {xTitle}
            </text>
            {series.map((s) => {
              const points: [number, number][] = [];
              const upper: string[] = [];
              const lower: string[] = [];
              for (let i = 0; i < Math.min(s.x.length, s.y.length); i++) {
                const value = s.y[i];
                if (!isNum(value) || !isNum(s.x[i])) continue;
                points.push([scales.sx(s.x[i]), scales.sy(value)]);
                const e = s.err?.[i];
                if (isNum(e)) {
                  upper.push(`${scales.sx(s.x[i]).toFixed(1)},${scales.sy(value + e).toFixed(1)}`);
                  lower.unshift(`${scales.sx(s.x[i]).toFixed(1)},${scales.sy(value - e).toFixed(1)}`);
                }
              }
              const kind = s.kind ?? "line";
              return (
                <g key={s.key}>
                  <clipPath id={`${clipBase}-${s.key}`}>
                    <rect ref={(element) => void (clips.current[s.key] = element)} x={-6} y={-6} width={plotW + 12} height={plotH + 12} />
                  </clipPath>
                  <g clipPath={`url(#${clipBase}-${s.key})`}>
                    {upper.length > 1 && <polygon points={[...upper, ...lower].join(" ")} fill={s.color} opacity={0.16} />}
                    {kind !== "points" && points.length > 1 && <path d={`M${points.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join("L")}`} fill="none" stroke={s.color} strokeWidth={1.8} strokeLinejoin="round" strokeLinecap="round" strokeDasharray={s.dash ? "5 3" : undefined} />}
                    {kind !== "line" && points.map(([x, y], i) => <circle key={i} cx={x} cy={y} r={kind === "points" ? 2.6 : 2.4} fill={s.color} stroke="var(--wb-stage)" strokeWidth={1} />)}
                  </g>
                  <circle ref={(element) => void (heads.current[s.key] = element)} r={3.6} fill={s.color} stroke="var(--wb-stage)" strokeWidth={1.6} opacity={0} />
                </g>
              );
            })}
            <line ref={cursorLine} y1={0} y2={plotH} stroke="var(--ink)" strokeWidth={1} opacity={0} pointerEvents="none" />
            {hover !== null && (
              <g pointerEvents="none">
                <line x1={scales.sx(hover)} x2={scales.sx(hover)} y1={0} y2={plotH} stroke="var(--ink-2)" strokeDasharray="2 2" />
                {series.map((s) => {
                  const i = nearest(s, hover);
                  return i >= 0 ? <circle key={s.key} cx={scales.sx(s.x[i])} cy={scales.sy(s.y[i] as number)} r={4} fill={s.color} stroke="var(--ink)" strokeWidth={1.4} /> : null;
                })}
              </g>
            )}
            <rect
              x={0}
              y={0}
              width={plotW}
              height={plotH}
              fill="transparent"
              onPointerMove={(event) => {
                const rect = event.currentTarget.getBoundingClientRect();
                const x = scales.xd[0] + ((event.clientX - rect.left) / (rect.width || 1)) * (scales.xd[1] - scales.xd[0]);
                // snap to the nearest sample of the first series that has one
                let snapped = x;
                for (const s of series) {
                  const i = nearest(s, x);
                  if (i >= 0) {
                    snapped = s.x[i];
                    break;
                  }
                }
                setHover(snapped);
                onHoverX?.(snapped);
              }}
              onPointerLeave={() => {
                setHover(null);
                onHoverX?.(null);
              }}
            />
          </g>
        </svg>
      )}
    </div>
  );
});

export interface BarDatum {
  label: string;
  value: number | null | undefined;
  color: string;
  /** printed at the end of the bar */
  text: string;
}

/** A few magnitudes side by side as thin horizontal bars from zero, each labelled with its value. */
export function MiniBars({ title, bars, note, noteShort, quotes, empty, height: fixedHeight }: { title: string; bars: BarDatum[]; note?: string; /** what the read-out says when `note` does not fit its two lines; the whole note stays in the tooltip */ noteShort?: string; /** strings of the result file that the note quotes word for word */ quotes?: string[]; empty?: string; height?: number }) {
  const [boxRef, box] = useBox<HTMLDivElement>();
  // the read-out has two lines of the chart's width (11 px monospace: 6.7 px a character, a CJK character 11 px); words wrap, so a line is counted short of full
  const noteWidth = [...(note ?? "")].reduce((sum, ch) => sum + (ch.charCodeAt(0) > 0x2e7f ? 11 : 6.7), 0);
  const shown = note && noteShort && box.width > 0 && noteWidth > 2 * (box.width - 16) * 0.86 ? noteShort : note;
  const height = fixedHeight ?? Math.max(64, Math.floor(box.height) - HEAD);
  const finite = bars.filter((b) => isNum(b.value));
  const max = finite.length ? Math.max(...finite.map((b) => b.value as number)) : 0;
  const labelW = 86;
  const valueW = 58;
  const plotW = Math.max(20, box.width - labelW - valueW - 8);
  const rowH = Math.min(24, (height - 6) / Math.max(1, bars.length));
  return (
    <div className={`mini ${fixedHeight === undefined ? "mini-fill" : ""}`} ref={boxRef}>
      <div className="mini-head">
        <span className="mini-title" title={note ? `${title}. ${note}` : title}>
          {title}
        </span>
        <span className="mini-readout" title={note}>
          <Quoted text={shown ?? ""} quotes={quotes} />
        </span>
      </div>
      {box.width > 0 && !finite.length && <div className="mini-empty" style={{ height }}>{empty ?? "n/a"}</div>}
      {box.width > 0 && finite.length > 0 && (
        <svg width={box.width} height={height} viewBox={`0 0 ${box.width} ${height}`} className="chart block" role="img" aria-label={`${title}: ${bars.map((b) => `${b.label} ${b.text}`).join(", ")}`}>
          <line x1={labelW} x2={labelW} y1={2} y2={bars.length * rowH + 2} stroke="var(--axis)" />
          {bars.map((bar, i) => {
            const y = 4 + i * rowH;
            const w = isNum(bar.value) && max > 0 ? Math.max(1, (bar.value / max) * plotW) : 0;
            return (
              <g key={bar.label}>
                <title>{`${bar.label}: ${bar.text}`}</title>
                <text className="axis-text" x={labelW - 6} y={y + rowH / 2 - 1} dy="0.32em" textAnchor="end" style={{ fill: "var(--ink-2)" }}>
                  {bar.label}
                </text>
                {/* 4 px rounded data-end, square at the baseline */}
                {w > 0 && <path d={`M${labelW},${y + 2} h${Math.max(0, w - 3)} a3,3 0 0 1 3,3 v${Math.max(0, rowH - 10 - 6)} a3,3 0 0 1 -3,3 h${-Math.max(0, w - 3)} z`} fill={bar.color} />}
                <text className="mark-value" x={labelW + w + 6} y={y + rowH / 2 - 1} dy="0.32em" style={{ fontSize: 11 }}>
                  {bar.text}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}
