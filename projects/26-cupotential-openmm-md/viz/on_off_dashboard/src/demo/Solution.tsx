/**
 * Time to solution: the break-even explorer of one leg of the FEP calculation.
 *
 * The reader drags the production length of a lambda window. For that length the wall time an
 * arm needs for the leg's windows is built from what demo3 measured: what a Context costs before
 * its first timed sample (creation, the first use, to which the plugin defers its device set-up
 * (upstream/plugins/openmm/tests/test_compact_policy.py), the first energy sweep), what every
 * window pays on top (state switch, warm-ups) and the sampling cost per ps times the length. The
 * chart shows the two lines on linear axes: where each starts is what the arm pays before any
 * sampling, how steeply it climbs is its cost per ps, where they cross is the break-even of the
 * result file.
 *
 * A Context can serve every window of an arm or only one; where the result file gives the model
 * for both, the reader can switch between them. Only one window length was run, in one of the two
 * ways. That point is marked and its numbers are the measured ones; everything else is a linear
 * extrapolation and is labelled as one.
 */
import { useId, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";


import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useLang } from "@/i18n";
import { COLOR } from "@/lib/derive";
import { breakEvenWords, contextWords, isMeasuredPoint, legFixed, legSeconds, partsOf } from "@/lib/fepTime";
import type { ContextMode, SetupPart, TimeModel } from "@/lib/fepTime";
import { duration, fixed, int, isNum, simLength, times } from "@/lib/format";
import { linear } from "@/lib/scale";
import { cn } from "@/lib/utils";
import { ratioWords } from "@/lib/verdict";
import { Empty, FlagTag, Verbatim } from "@/sections/kit";
import { useSize } from "./kit";

const THUMB = 14; // px, width of the slider thumb (.slider in index.css)

/** A round upper end for the length axis: it shows the measured length, the break-even and room beyond both. */
function axisEnd(model: TimeModel, mode: ContextMode): number {
  const breakEven = model.breakEven[mode] ?? null;
  const need = Math.max(3 * model.productionPs, breakEven ? 2.6 * breakEven : 0, 200);
  const power = 10 ** Math.floor(Math.log10(need));
  return [1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].map((m) => m * power).find((v) => v >= need) ?? need;
}

/** The unit a wall-time axis is drawn in: seconds, minutes or hours, whichever keeps its ticks short. */
function timeUnit(seconds: number): { per: number; name: string } {
  return seconds >= 3 * 3600 ? { per: 3600, name: "h" } : seconds >= 300 ? { per: 60, name: "min" } : { per: 1, name: "s" };
}

/** An OFF ÷ ON ratio as it is printed: two decimals, three below 0.1. */
function ratioText(value: number): string {
  return Number.isFinite(value) ? times(value, value < 0.1 ? 3 : 2) : "n/a";
}

const MODE_WORDS: Record<ContextMode, string> = { shared: "one per arm", "per-window": "one per window" };
const modeZh = (mode: ContextMode) => (mode === "shared" ? "每条路径一个" : "每个窗口一个");

interface Piece {
  key: string;
  label: string;
  seconds: number;
  shade: number | null;
}

/** One arm's leg as a stacked bar: what it pays before sampling in greys, then the sampling in the arm's colour. */
function LegBar({ label, pieces, color, scaleMax, width }: { label: string; pieces: Piece[]; color: string; scaleMax: number; width: number }) {
  const total = pieces.reduce((sum, piece) => sum + piece.seconds, 0);
  const left = 34;
  const right = 72;
  const plotW = Math.max(40, width - left - right);
  const sx = (seconds: number) => (scaleMax > 0 ? (seconds / scaleMax) * plotW : 0);
  // where every piece starts: the widths of the ones before it
  const starts = pieces.map((_, index) => pieces.slice(0, index).reduce((sum, piece) => sum + sx(piece.seconds), 0));
  return (
    <svg width={width} height={30} viewBox={`0 0 ${width} 30`} className="block overflow-visible" role="img" aria-label={`${label}: ${pieces.map((piece) => `${piece.label} ${duration(piece.seconds)}`).join(", ")}, total ${duration(total)}`}>
      <text className="mark-label" x={0} y={15} dy="0.32em" style={{ fontWeight: 600, fill: "var(--ink)" }}>
        {label}
      </text>
      <g transform={`translate(${left},4)`}>
        {pieces.map((piece, index) => (
          <rect key={piece.key} x={starts[index]} y={0} width={Math.max(0, sx(piece.seconds) - 1)} height={22} fill={piece.shade === null ? color : "var(--ink)"} opacity={piece.shade ?? 1}>
            <title>{`${piece.label}: ${duration(piece.seconds)}`}</title>
          </rect>
        ))}
        <text className="mark-value" x={sx(total) + 7} y={11} dy="0.32em">
          {duration(total)}
        </text>
      </g>
    </svg>
  );
}

/** The words a set-up part is listed with in the table of the explorer: a total over the windows (or Contexts) of its group. */
function partWords(part: SetupPart, group: "oneoff" | "overhead", lang: "zh" | "en"): string {
  const zh = lang === "zh";
  if (part.key === "first_use_s") return zh ? "首次使用（插件把设备初始化推迟到这里）" : "First use (the plugin's deferred device set-up)";
  if (part.key === "context_s") return zh ? "建立 Context" : "Building the Context";
  if (part.key === "thermal_warmup_s") return zh ? "基准测试自带的热预热（两条路径相同），各窗口之和" : "The benchmark's thermal warm-up, same in both arms, all windows";
  if (part.key === "state_switch_s") return zh ? "把 Context 切换到窗口的状态，各窗口之和" : "Moving the Context to the window, all windows";
  if (part.key === "warmup_s") return zh ? "预热步，各窗口之和" : "Warm-up steps, all windows";
  if (part.key === "first_sweep_s") return group === "overhead" ? (zh ? "每个窗口一次不计时的能量扫描，各窗口之和" : "One untimed energy sweep per window, all windows") : zh ? "第一次能量扫描" : "First energy sweep";
  return part.label.charAt(0).toUpperCase() + part.label.slice(1);
}

export function Solution({
  model,
  edge = null,
  what,
  unfinished = null,
  voidReason = null,
  fill = false,
}: {
  /** the model on show: one leg, or the legs of the edge combined (lib/fepTime.combineModels) */
  model: TimeModel | null;
  /** the whole edge, for the read-out "wall time per edge"; null when `model` is the edge itself or there is one leg */
  edge?: TimeModel | null;
  /** what the model is of, as it is named in labels: "complex leg", "the edge (both legs)" */
  what: string;
  /** the stage a demo3 run stopped at, when it did not finish */
  unfinished?: string | null;
  /** why demo3 found nothing to compare, when it says so */
  voidReason?: string | null;
  fill?: boolean;
}) {
  const { t, lang } = useLang();
  // the box of chart and read-out: its width lays the two out, and on the stage its height is what the chart may take
  const [ref, grid] = useSize<HTMLDivElement>();
  const width = grid.width;
  // the controls above the chart: on the stage the chart takes exactly what they leave
  const [controlsRef, controls] = useSize<HTMLDivElement>();
  const [chosen, setChosen] = useState<number | null>(null);
  const [picked, setPicked] = useState<ContextMode | null>(null);
  const plotRef = useRef<SVGRectElement>(null);
  const uid = useId();
  if (!model) {
    return (
      <div className="p-4">
        <Empty
          what={
            voidReason
              ? t("demo3 没有找到两条路径都干净、都是有限值的窗口，所以没有可以外推的数据。", "demo3 found no window that is clean and finite in both arms, so there is nothing to extrapolate from.")
              : t("这个数据集里没有两条路径各自的启动开销和采样时间，所以没有可以外推的数据。", "This data set holds no set-up time and sampling time for both arms, so there is nothing to extrapolate.")
          }
          command="bash in_env.sh python demo3_fep_on_off.py"
        >
          {voidReason ? `${t("文件记录的原因：", "Recorded reason: ")}${voidReason}` : t("这个探索器需要每条路径在采样之前付出的时间，以及每皮秒采样的开销。", "The explorer needs what each arm pays before sampling and its sampling cost per ps.")}
        </Empty>
      </div>
    );
  }
  const mode: ContextMode = picked && model.modes.includes(picked) ? picked : model.mode;
  const asRun = mode === model.mode;
  const end = axisEnd(model, mode);
  const ps = chosen === null ? model.productionPs : Math.max(0, Math.min(end, chosen));
  const atMeasured = isMeasuredPoint(model, ps, mode);
  // at the one point that was run the numbers are the measured ones; everywhere else the model's
  const [tOff, tOn] = atMeasured ? [model.off.totals.all, model.on.totals.all] : [legSeconds(model, "off", ps, mode), legSeconds(model, "on", ps, mode)];
  const ratio = tOff / tOn;
  const breakEven = (model.breakEven[mode] ?? null) !== null && (model.breakEven[mode] as number) > 0 ? (model.breakEven[mode] as number) : null;
  const limit = model.off.rate / model.on.rate;
  const pieces = (key: "off" | "on"): Piece[] => {
    const arm = model[key];
    const fixedCost = legFixed(model, key, mode);
    const [oneOff, overhead, sampling] = atMeasured ? [arm.totals.oneOff, arm.totals.overhead, arm.totals.dynamics + arm.totals.energy] : [fixedCost.oneOff, fixedCost.overhead, legSeconds(model, key, ps, mode) - fixedCost.oneOff - fixedCost.overhead];
    return [
      { key: "one-off", label: "one-off cost of the Contexts", seconds: oneOff, shade: 0.74 },
      { key: "overhead", label: "per-window overhead", seconds: overhead, shade: 0.34 },
      { key: "sampling", label: `sampling ${simLength(ps)} per window`, seconds: sampling, shade: null },
    ];
  };
  const [piecesOff, piecesOn] = [pieces("off"), pieces("on")];

  // ---- geometry -------------------------------------------------------------------------------
  const wide = fill || width >= 900;
  const chartW = wide ? Math.floor((width - 36) * 0.58) : width;
  const sideW = wide ? width - chartW - 36 : width;
  const M = { top: 30, right: 58, bottom: 40, left: 54 };
  const height = fill ? Math.max(140, grid.height - controls.height - 4) : 330;
  const plotW = Math.max(80, chartW - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const sx = linear([0, end], [0, plotW], Math.max(3, Math.floor(plotW / 90)), false);
  const yMax = Math.max(legSeconds(model, "off", end, mode), legSeconds(model, "on", end, mode), asRun ? model.off.totals.all : 0, asRun ? model.on.totals.all : 0);
  const unit = timeUnit(yMax);
  const sy = linear([0, yMax / unit.per], [plotH, 0], Math.max(3, Math.floor(plotH / 50)));
  const y = (seconds: number) => sy(seconds / unit.per);
  const xSel = sx(ps);
  const markLeft = (value: number) => `calc(${((value / end) * 100).toFixed(2)}% + ${((0.5 - value / end) * THUMB).toFixed(1)}px)`;
  const drag = (event: ReactPointerEvent<SVGRectElement>) => {
    if (event.type === "pointermove" && event.buttons === 0) return;
    if (event.type === "pointerdown") event.currentTarget.setPointerCapture(event.pointerId);
    const rect = plotRef.current?.getBoundingClientRect();
    if (!rect) return;
    setChosen(Math.round(Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width)) * end));
  };
  const presets = [
    { label: `${asRun ? t("实测", "measured") : t("实际运行的长度", "the length run")} · ${simLength(model.productionPs)}`, value: model.productionPs },
    ...(breakEven && breakEven < end ? [{ label: `${t("持平点", "break-even")} · ${simLength(breakEven)}`, value: breakEven }] : []),
    ...[1000, 2000, 5000].filter((v) => v <= end && Math.abs(v - model.productionPs) > 1).map((v) => ({ label: simLength(v), value: v })),
  ];
  const lines = [
    { key: "off" as const, color: COLOR.off, label: "OFF" },
    { key: "on" as const, color: COLOR.on, label: "ON" },
  ];
  // the verdict stands right of the hairline; left of it near the right edge, or when the break-even line would run through it
  const flip = xSel > plotW - 150 || (breakEven !== null && sx(breakEven) > xSel && sx(breakEven) - xSel < 150 && xSel > 150);
  const scaleMax = Math.max(tOff, tOn);
  // the whole edge at the chosen length, in the chosen way of using Contexts: measured where it was run, else the model
  const edgeModel = edge && edge.modes.includes(mode) ? edge : null;
  const edgeMeasured = edgeModel !== null && isMeasuredPoint(edgeModel, ps, mode);
  const edgeTimes = edgeModel ? (edgeMeasured ? [edgeModel.off.totals.all, edgeModel.on.totals.all] : [legSeconds(edgeModel, "off", ps, mode), legSeconds(edgeModel, "on", ps, mode)]) : null;
  const other = model.modes.find((each) => each !== mode);
  const otherBreakEven = other ? (model.breakEven[other] ?? null) : null;
  // "11" for a leg, "11 + 11" for an edge of two legs
  // with no-break spaces: the multiplier of a row label never breaks across two lines
  // in a scene of the story (fill) the sum is set tight, "11+11": the labels that carry it then keep to one line
  const windows = (model.parts ? model.parts.map((part) => int(part.n)).join(fill ? "+" : " + ") : int(model.n)).replace(/ /g, "\u00a0");
  const fromLegs = model.source === "legs";
  const zh = lang === "zh";
  /*
   * The rows of the table: [label, OFF seconds, ON seconds, kind]. Every row is a total of the
   * windows (or Contexts) it names, so the part rows of a group add up to the group's sum row:
   * the parts are scaled to that sum in the proportions the result file records (for the overhead,
   * the sums over the windows used: lib/fepTime overheadSums).
   */
  const group = (name: "oneoff" | "overhead", which: "oneOffParts" | "overheadSums", sums: [number, number]) => {
    const [off, on] = [partsOf(model.off[which], sums[0]), partsOf(model.on[which], sums[1])];
    const keys = Array.from(new Set([...on, ...off].map((part) => part.key)));
    if (fill || keys.length < 2) return [];
    return keys.map((key) => {
      const part = (on.find((p) => p.key === key) ?? off.find((p) => p.key === key)) as SetupPart;
      return { label: partWords(part, name, lang), off: off.find((p) => p.key === key)?.seconds ?? 0, on: on.find((p) => p.key === key)?.seconds ?? 0, kind: "part" as const, group: name };
    });
  };
  const rows: { label: string; off: number; on: number; kind: "part" | "sum" | "all"; group?: "oneoff" | "overhead" }[] = [
    ...group("oneoff", "oneOffParts", [piecesOff[0].seconds, piecesOn[0].seconds]),
    {
      label: zh
        ? mode === "shared"
          ? `Context 的一次性开销${model.legs > 1 ? "（每支付一次）" : ""}`
          : `一次性开销 × ${windows} 个 Context`
        : fill
          ? mode === "shared"
            ? `One-off cost of the Context${model.legs > 1 ? "s" : ""}`
            : `One-off cost × ${windows} Contexts`
          : `Before the first sample of a Context${mode === "shared" ? (model.legs > 1 ? ", paid once per leg" : ", paid once") : ` × ${windows}`}`,
      off: piecesOff[0].seconds,
      on: piecesOn[0].seconds,
      kind: "sum",
      group: "oneoff",
    },
    ...group("overhead", "overheadSums", [piecesOff[1].seconds, piecesOn[1].seconds]),
    { label: zh ? `每个窗口的额外开销 ×\u00a0${windows}` : `Per-window overhead ×\u00a0${windows}`, off: piecesOff[1].seconds, on: piecesOn[1].seconds, kind: "sum", group: "overhead" },
    {
      label: zh ? `采样 ${windows} × ${simLength(ps)}` : fill || model.legs > 1 ? `Sampling ${windows} × ${simLength(ps)}` : `Sampling ${windows} × ${simLength(ps)} at ${fixed(model.off.rate * 1000, 1)} / ${fixed(model.on.rate * 1000, 1)} s per ns`,
      off: piecesOff[2].seconds,
      on: piecesOn[2].seconds,
      kind: "sum",
    },
    { label: zh ? `${what}合计` : `All of ${what}`, off: tOff, on: tOn, kind: "all" },
  ];
  return (
    <div className={cn("px-4 pt-3", fill ? "flex h-full min-h-0 flex-col overflow-hidden pb-2.5" : "pb-4")}>
      <div ref={ref} className={cn(fill && "min-h-0 flex-1 overflow-hidden")}>
        {width > 0 && (
          <div className={cn("print-stack", wide ? "grid grid-cols-[minmax(0,58fr)_minmax(0,42fr)] gap-x-9" : "space-y-5")}>
            <div className="min-w-0">
              <div ref={controlsRef} className="pt-1">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
                <label htmlFor={`${uid}-length`} className="label">
                  {fill ? t("窗口长度", "Window length") : t("每个窗口的采样长度", "Production per window")}
                </label>
                {/* a fixed width: the row never reflows while the value changes */}
                <output htmlFor={`${uid}-length`} className="readout inline-block min-w-[8ch] text-[20px]">
                  {simLength(ps)}
                </output>
                {model.modes.length > 1 && (
                  <div className="ml-auto flex items-center gap-2">
                    <span id={`${uid}-contexts`} className="label">
                      {t("Context 的用法", "Contexts")}
                    </span>
                    <ToggleGroup type="single" size="sm" value={mode} onValueChange={(value) => value && setPicked(value as ContextMode)} aria-labelledby={`${uid}-contexts`}>
                      {model.modes.map((each) => (
                        <ToggleGroupItem key={each} value={each} title={contextWords(model, each)}>
                          {lang === "zh" ? (each === "shared" ? "每条路径一个" : "每个窗口一个") : fill ? MODE_WORDS[each].replace("one ", "") : MODE_WORDS[each]}
                          {each === model.mode ? t(" · 实际运行", " · as run") : ""}
                        </ToggleGroupItem>
                      ))}
                    </ToggleGroup>
                  </div>
                )}
              </div>
              {/* the presets have a row of their own, whatever the width */}
              <div className="mt-2 flex flex-wrap gap-1.5">
                {presets.map((preset) => (
                  <button key={preset.label} type="button" className="btn h-7 px-2" aria-pressed={Math.abs(preset.value - ps) < end / 800} onClick={() => setChosen(preset.value)}>
                    {preset.label}
                  </button>
                ))}
              </div>
              <div className="relative mt-1 pb-5 pt-1" style={{ marginLeft: M.left - THUMB / 2, width: plotW + THUMB }}>
                <input
                  id={`${uid}-length`}
                  type="range"
                  className="slider block"
                  min={0}
                  max={end}
                  step={end / 500}
                  value={ps}
                  onChange={(event) => setChosen(Number(event.target.value))}
                  aria-valuetext={`${simLength(ps)} per window: OFF ${duration(tOff)}, ON ${duration(tOn)}, ${ratioWords(ratio)}`}
                />
                <span className="pointer-events-none absolute bottom-0 -translate-x-1/2 whitespace-nowrap text-[11px] leading-none text-ink-2" style={{ left: markLeft(model.productionPs) }}>
                  <span className="absolute bottom-[13px] left-1/2 h-[9px] w-px bg-ink" />
                  {asRun ? t("实测的那次运行", "measured run") : t("实际运行的长度", "the length run")}
                </span>
              </div>
              </div>
              <svg
                width={chartW}
                height={height}
                viewBox={`0 0 ${chartW} ${height}`}
                className="chart block select-none overflow-visible"
                role="img"
                aria-label={`Wall time of the leg's ${model.n} windows against the production length of one window, both arms, a linear extrapolation. At ${simLength(ps)}: OFF ${duration(tOff)}, ON ${duration(tOn)}, ${ratioWords(ratio)}.`}
              >
                <g transform={`translate(${M.left},${M.top})`}>
                  <text className="axis-title" x={-M.left + 2} y={-16}>
                    {/* in a scene of the story the plot is too narrow for the long title beside the key of the line styles: the table beside it names what the time is of */}
                    {fill ? t(`墙钟时间，${unit.name}`, `wall time, ${unit.name}`) : t(`${what}的墙钟时间，${unit.name}`, `wall time of ${what}, ${unit.name}`)}
                  </text>
                  <text className="axis-text" x={plotW} y={-16} textAnchor="end">
                    {asRun ? (lang === "zh" ? "虚线：线性外推 · 点：实测" : plotW < 560 ? "dashed: extrapolated · points: measured" : "dashed = linear extrapolation · points = measured") : lang === "zh" ? "没有这样运行过：两条线都是模型" : plotW < 560 ? "not run this way: the model" : "not run this way: both lines are the model"}
                  </text>
                  {sy.ticks.map((tick) => (
                    <g key={`y${tick}`}>
                      <line x1={0} x2={plotW} y1={sy(tick)} y2={sy(tick)} stroke="var(--grid)" />
                      <text className="axis-text" x={-8} y={sy(tick)} dy="0.32em" textAnchor="end">
                        {String(tick)}
                      </text>
                    </g>
                  ))}
                  {sx.ticks.map((tick) => (
                    <g key={`x${tick}`} transform={`translate(${sx(tick)},${plotH})`}>
                      <line y2={4} stroke="var(--axis)" />
                      <text className="axis-text" y={16} textAnchor="middle">
                        {tick === 0 ? "0" : simLength(tick)}
                      </text>
                    </g>
                  ))}
                  <line x1={0} x2={plotW} y1={plotH} y2={plotH} stroke="var(--axis)" />
                  <text className="axis-title" x={plotW} y={plotH + 33} textAnchor="end">
                    {t("每个窗口的采样长度", "production length of one window")}
                  </text>

                  {/* the break-even of the result file: where the two lines cross */}
                  {breakEven !== null && breakEven < end && (
                    <g>
                      <line x1={sx(breakEven)} x2={sx(breakEven)} y1={0} y2={plotH} stroke="var(--ink-3)" />
                      <text className="mark-label" x={sx(breakEven) + 6} y={12} style={{ fontSize: 11, paintOrder: "stroke", stroke: "var(--surface)", strokeWidth: 4, strokeLinejoin: "round" }}>
                        {t("持平点", "break-even")} {simLength(breakEven)}
                      </text>
                    </g>
                  )}
                  {/* the length that was run */}
                  <line x1={sx(model.productionPs)} x2={sx(model.productionPs)} y1={plotH} y2={plotH + 8} stroke="var(--ink)" strokeWidth={2} />

                  {lines.map(({ key, color, label }) => {
                    const [start, finish] = [legSeconds(model, key, 0, mode), legSeconds(model, key, end, mode)];
                    return (
                      <g key={label}>
                        <line x1={0} x2={plotW} y1={y(start)} y2={y(finish)} stroke={color} strokeWidth={2} strokeDasharray="6 4" strokeLinecap="round" />
                        {/* where the line starts is what the arm pays before any sampling: a tick on the axis */}
                        <line x1={-5} x2={5} y1={y(start)} y2={y(start)} stroke={color} strokeWidth={3} />
                        {/* the label stands clear of the ring that the chosen length draws on the line */}
                        <text className="mark-label" x={plotW + 14} y={y(finish)} dy="0.32em" style={{ fontWeight: 600 }}>
                          {label}
                        </text>
                        {asRun && (
                          <circle cx={sx(model.productionPs)} cy={y(model[key].totals.all)} r={5} fill={color} stroke="var(--surface)" strokeWidth={2}>
                            <title>{`${label}, measured: ${duration(model[key].totals.all)} for the ${model.n} windows of ${simLength(model.productionPs)}`}</title>
                          </circle>
                        )}
                      </g>
                    );
                  })}

                  {/* the chosen length: a hairline, a ring on each line, the gap between them named */}
                  <line x1={xSel} x2={xSel} y1={0} y2={plotH} stroke="var(--ink)" strokeWidth={1} />
                  <line x1={xSel} x2={xSel} y1={Math.min(y(tOff), y(tOn))} y2={Math.max(y(tOff), y(tOn))} stroke="var(--ink)" strokeWidth={3} />
                  <circle cx={xSel} cy={y(tOff)} r={7} fill="var(--surface)" stroke={COLOR.off} strokeWidth={2.5} />
                  <circle cx={xSel} cy={y(tOn)} r={7} fill="var(--surface)" stroke={COLOR.on} strokeWidth={2.5} />
                  <g transform={`translate(${xSel + (flip ? -10 : 10)},32)`}>
                    <text className="mark-value" textAnchor={flip ? "end" : "start"} style={{ fontSize: 13, fontWeight: 650, paintOrder: "stroke", stroke: "var(--surface)", strokeWidth: 4, strokeLinejoin: "round" }}>
                      {Math.abs(ratio - 1) < 0.005 ? t("持平", "break-even") : ratioWords(ratio, lang)}
                    </text>
                  </g>
                  <rect ref={plotRef} x={0} y={0} width={plotW} height={plotH} fill="transparent" style={{ cursor: "ew-resize", touchAction: "none" }} onPointerDown={drag} onPointerMove={drag} />
                </g>
              </svg>
            </div>

            {/* the read-out: the same two numbers as the chart at the chosen length, taken apart */}
            <div className={cn("min-w-0 self-start", fill && "pt-1")}>
              <div className="label">
                {what} · {t(`${windows} 个窗口 × ${simLength(ps)}`, fill ? `${windows} × ${simLength(ps)}` : `${windows} windows of ${simLength(ps)}`)} ·{" "}
                {atMeasured ? t("实际运行：实测", fill ? "measured" : "the run as it was made: measured") : asRun ? t("线性外推", "linear extrapolation") : t("没有这样运行过：模型", fill ? "not run: the model" : "not run this way: the model")}
              </div>
              <div className={cn("flex flex-wrap items-baseline gap-x-3 gap-y-1", fill ? "mt-1" : "mt-2")} data-ratio-row="explorer">
                <span className={cn("readout", fill ? "text-[32px]" : "text-[44px]")} data-ratio="value">
                  {ratioText(ratio)}
                </span>
                <span className="text-[13px] text-ink-2">
                  {t("OFF ÷ ON 墙钟时间：", "OFF ÷ ON wall time: ")}
                  <strong className="font-semibold text-ink">{Math.abs(ratio - 1) < 0.005 ? `${t("持平：", "break-even: ")}${ratioWords(ratio, lang)}` : ratioWords(ratio, lang)}</strong>
                </span>
                <span className="sr-only">
                  OFF <span data-ratio="off">{duration(tOff)}</span>, ON <span data-ratio="on">{duration(tOn)}</span>
                </span>
              </div>
              <div className={cn("space-y-1", fill ? "mt-2" : "mt-3")}>
                <LegBar label="OFF" pieces={piecesOff} color={COLOR.off} scaleMax={scaleMax} width={sideW} />
                <LegBar label="ON" pieces={piecesOn} color={COLOR.on} scaleMax={scaleMax} width={sideW} />
              </div>
              <table className={cn("w-full border-collapse text-[12.5px]", fill ? "mt-2 leading-tight" : "mt-3")}>
                <thead>
                  <tr>
                    <th className="label border-b border-rule py-1.5 text-left font-normal">{t(`${what}的墙钟时间`, `Wall time of ${what}`)}</th>
                    <th className="label border-b border-rule py-1.5 pl-3 text-right font-normal">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-off" />
                      OFF
                    </th>
                    <th className="label border-b border-rule py-1.5 pl-3 text-right font-normal">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-on" />
                      ON
                    </th>
                    <th className="label whitespace-nowrap border-b border-rule py-1.5 pl-3 text-right font-normal">OFF ÷ ON</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => (
                    <tr key={`${row.group ?? ""}:${row.label}`} className={cn("border-b", row.kind === "all" ? "border-rule font-semibold" : "border-grid")} data-ratio-row={row.kind === "part" ? undefined : "explorer-table"} data-time-group={row.group} data-time-kind={row.kind}>
                      <td className={cn("py-1", row.kind === "part" ? "pl-4 text-ink-3" : row.kind === "all" ? "py-1.5 text-ink" : "text-ink-2")}>
                        {row.kind === "sum" && <span className="mr-2 inline-block h-2 w-2 align-[0px]" style={row.off === piecesOff[2].seconds && row.on === piecesOn[2].seconds ? { background: "linear-gradient(90deg, var(--off) 50%, var(--on) 50%)" } : { background: "var(--ink)", opacity: row.off === piecesOff[1].seconds && row.on === piecesOn[1].seconds ? 0.34 : 0.74 }} />}
                        {row.label}
                      </td>
                      <td className={cn("num whitespace-nowrap py-1 pl-3 text-right text-ink", row.kind === "part" && row.off > 10 * row.on && "font-semibold")} data-ratio="off">
                        {duration(row.off)}
                      </td>
                      <td className={cn("num whitespace-nowrap py-1 pl-3 text-right text-ink", row.kind === "part" && row.on > 10 * row.off && "font-semibold")} data-ratio="on">
                        {duration(row.on)}
                      </td>
                      <td className="num whitespace-nowrap py-1 pl-3 text-right text-ink" data-ratio="value">
                        {row.kind === "part" ? "" : row.on > 0 ? ratioText(row.off / row.on) : "n/a"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {/* the read-out the explorer exists for: what one edge costs at this window length, on this GPU */}
              {edgeTimes && !(fill && edge === model) && (
                <div className={cn("border border-rule bg-surface-2 px-3 py-2", fill ? "mt-2" : "mt-3")} data-ratio-row="explorer-edge">
                  <div className="label leading-snug">
                    {t(`这条边（各支合计）在每窗口 ${simLength(ps)} 时的墙钟时间，这块 GPU`, `wall time per edge (all legs) at ${simLength(ps)} per window, on this GPU`)} · {edgeMeasured ? t("实测", "measured") : t("线性外推", "a linear extrapolation")}
                  </div>
                  <div className="num mt-1.5 flex flex-wrap items-baseline gap-x-4 gap-y-1 text-[15px] font-semibold text-ink">
                    <span className="whitespace-nowrap">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-off" />
                      OFF <span data-ratio="off">{duration(edgeTimes[0])}</span>
                    </span>
                    <span className="whitespace-nowrap">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px] bg-on" />
                      ON <span data-ratio="on">{duration(edgeTimes[1])}</span>
                    </span>
                    <span className="whitespace-nowrap text-[13px] font-normal text-ink-2">
                      OFF ÷ ON <span data-ratio="value">{ratioText(edgeTimes[0] / edgeTimes[1])}</span> · {ratioWords(edgeTimes[0] / edgeTimes[1], lang)}
                    </span>
                  </div>
                </div>
              )}
              <dl className={cn("mt-3 grid-cols-[minmax(0,1fr)_auto] gap-x-4 gap-y-1 text-[12px] text-ink-2", fill ? "hidden" : "grid")}>
                <dt>
                  {fromLegs ? t("整条边的持平点，由本页从各支的模型算出", "Break-even of the edge, computed here from the legs' models") : t("结果文件给出的持平点", "Break-even of the result file")}
                  {t(`，Context ${modeZh(mode)}`, `, Contexts ${MODE_WORDS[mode]}`)}
                </dt>
                <dd className="num text-right text-ink">{breakEven ? t(`每窗口 ${simLength(breakEven)}`, `${simLength(breakEven)} per window`) : t("无", "none")}</dd>
                {other && (
                  <>
                    <dt>{t(`Context ${modeZh(other)}时`, `The same with Contexts ${MODE_WORDS[other]}`)}</dt>
                    <dd className="num text-right text-ink">{isNum(otherBreakEven) && otherBreakEven > 0 ? t(`每窗口 ${simLength(otherBreakEven)}`, `${simLength(otherBreakEven)} per window`) : t("无", "none")}</dd>
                  </>
                )}
                {!other && model.oneContextTotalPs !== null && model.oneContextTotalPs > 0 && (
                  <>
                    <dt>{t("如果一个 Context 用于所有窗口：总采样", "If one Context served every window: sampling in all")}</dt>
                    <dd className="num text-right text-ink">
                      {simLength(model.oneContextTotalPs)} = {simLength(model.oneContextTotalPs / model.n)} × {int(model.n)}
                    </dd>
                  </>
                )}
                {!fill && (
                  <>
                    <dt>{t("窗口很长时比值的极限（每皮秒的开销，OFF ÷ ON）", "Limit of the ratio for very long windows (cost per ps, OFF ÷ ON)")}</dt>
                    <dd className="num text-right text-ink">{times(limit)}</dd>
                  </>
                )}
              </dl>
            </div>
          </div>
        )}
      </div>
      <div className={cn("flex items-start gap-1.5 border-t border-rule text-[12px] leading-snug text-ink-2", fill ? "mt-1.5 shrink-0 flex-row flex-wrap items-center gap-x-4 pt-2" : "mt-4 flex-col pt-2.5")}>
        {fill ? (
          <span>
            <strong className="font-semibold text-ink">{t("线性外推", "A linear extrapolation")}</strong>
            {t(`，依据是实际运行的那一个窗口长度（${simLength(model.productionPs)}）。持平点：`, ` from the one window length that was run (${simLength(model.productionPs)}). Break-even: `)}
            <span className="num text-ink">{breakEven ? simLength(breakEven) : t("无", "none")}</span> {t(mode === "shared" ? "（每条路径一个 Context）" : "（每个窗口一个 Context）", `with Contexts ${MODE_WORDS[mode]}`)}
            {other ? (
              <>
                , <span className="num text-ink">{isNum(otherBreakEven) && otherBreakEven > 0 ? simLength(otherBreakEven) : t("无", "none")}</span> {t(other === "shared" ? "（每条路径一个）" : "（每个窗口一个）", `with ${MODE_WORDS[other]}`)}
              </>
            ) : null}
            .
          </span>
        ) : (
          <span className="max-w-[118ch]">
            {lang === "zh" ? (
              <span lang="zh-Hans">
                <strong className="font-semibold text-ink">线性外推。</strong>只实际运行了每窗口 {simLength(model.productionPs)} 这一个长度（{contextWords(model, model.mode, "zh")}）；两条线假定采样之前付出的时间与窗口长度无关、每皮秒的开销不变，这两点都没有在别的长度上检验过。
                {breakEven ? `两条线在每窗口约 ${simLength(breakEven)} 处相交：从那里起，外推给出 ON 的墙钟时间更短。` : "两条线在正的窗口长度上不相交。"}
                {asRun ? "" : `这里画的是${contextWords(model, mode, "zh")}的情形，没有这样运行过。`}
                {model.conditions.cudaCacheDisabled === true ? "驱动的 JIT 缓存已关闭（CUDA_CACHE_DISABLE=1）。" : model.conditions.cudaCacheDisabled === false ? "驱动的 JIT 缓存是开着的。" : ""}
                {`${model.off.windows} 对窗口里用了 ${model.off.used} 对`}
                {model.source === "windows" ? "；demo3 还没有写出比较结果，这里把它的公式用在了这些窗口上" : fromLegs ? `；两条线是 ${int(model.legs)} 支的模型之和，交点由本页算出` : ""}。
                {model.includes ? (
                  <>
                    {" "}实测的墙钟时间包括：<Verbatim>{model.includes}</Verbatim>。
                  </>
                ) : null}
                {model.excludes ? (
                  <>
                    {" "}不包括：<Verbatim>{model.excludes}</Verbatim>。
                  </>
                ) : null}
              </span>
            ) : (
              <>
                <strong className="font-semibold text-ink">A linear extrapolation.</strong> Only {simLength(model.productionPs)} per window was run, with {contextWords(model)}; the lines take what an arm pays
                before sampling as independent of the window length and the cost per ps as constant, and neither was checked at another length. The lines {breakEvenWords(model, simLength, mode)}.
                {asRun ? "" : ` They are drawn here for ${contextWords(model, mode)}, which was not run.`}
                {model.conditions.cudaCacheDisabled === true ? " The driver's JIT cache was switched off (CUDA_CACHE_DISABLE=1)." : model.conditions.cudaCacheDisabled === false ? " The driver's JIT cache was on." : ""} {model.off.used} of{" "}
                {model.off.windows} window pairs are used{model.source === "windows" ? "; demo3 had not written its comparison, so its formulas were applied here to those windows" : fromLegs ? `; the lines are the sum of the models of the ${int(model.legs)} legs, and their crossing is computed on this page` : ""}.
                {model.includes ? ` The measured wall time includes ${model.includes}.` : ""}
                {model.excludes ? ` It leaves out ${model.excludes}.` : ""}
              </>
            )}
          </span>
        )}
        {unfinished && <FlagTag severity="crit">{t(`demo3 停在了 "${unfinished}" 阶段：两条线只依据已完成的窗口`, `demo3 stopped at stage "${unfinished}": the lines rest on the windows finished so far`)}</FlagTag>}
        {model.excluded.length > 0 && (
          <FlagTag>
            {t("因为不是两条路径都干净而没有计入两条线：", "left out of the lines as not clean in both arms: ")}
            {model.excluded.map((e) => `λ ${e.lambda ?? e.index} (${e.reason})`).join(", ")}
          </FlagTag>
        )}
        {model.tainted > 0 && <FlagTag>{t(`用到的窗口里有 ${model.tainted} 对采样时 GPU 被别的任务占用：这些计时不干净`, `${model.tainted} of the window pairs used were sampled while another job used the GPU: these timings are not clean`)}</FlagTag>}
      </div>
    </div>
  );
}
