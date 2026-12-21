/**
 * The lanes of the story's third scene: every benchmark protein of demo2 as a lane with an OFF
 * and an ON runner.
 *
 * All runners get the same GPU time (LANE_GPU_HOURS) and move at their measured ns/day, so the
 * distance a runner covers is the nanoseconds it simulates. Each lane is as long as its faster
 * runner's distance: where the other runner stands at the end is its share of that distance (the
 * ratio of the two arms' ns/day, taken so that it is at most one), and the dashed line that joins
 * those marks down the lanes shows how that share changes with system size.
 *
 * The speedup is written at the finish and not before: while the runners move nothing gives the
 * result away. A lane whose run carries a data-quality flag wears the flag sign from the start,
 * at full strength; a note (a condition the run records, not a defect) wears the neutral note sign.
 *
 * The lanes take whatever number of systems the data has and fill the box they are given.
 */
import { useEffect, useRef } from "react";

import { useWidth } from "@/components/chart/Figure";
import { NoteGlyph, WarnGlyph } from "@/components/chart/marks";
import { pick, useLang } from "@/i18n";
import { flagText } from "@/lib/derive";
import { fixed, int, isNum, nsPerDay, times } from "@/lib/format";
import { usePlayback } from "@/lib/playback";
import { LANE_GPU_HOURS, LANE_SECONDS, lanesOf } from "@/lib/story";
import type { Lane } from "@/lib/story";
import type { Ensemble, MdBlock } from "@/lib/types";
import { rangeText } from "@/lib/words";
import { Empty } from "@/sections/kit";
import { Transport, playerKeys, useSize } from "./kit";

/** The decimals a nanosecond count needs at its size: 271.6, 15.42, 0.812. */
function nsDigits(value: number): number {
  return value >= 100 ? 1 : value >= 10 ? 2 : 3;
}

/** "hh:mm:ss" of GPU time. */
function clock(hours: number): string {
  const total = Math.round(hours * 3600);
  const part = (value: number) => String(value).padStart(2, "0");
  return `${part(Math.floor(total / 3600))}:${part(Math.floor((total % 3600) / 60))}:${part(total % 60)}`;
}

interface RunnerRefs {
  bar: SVGRectElement | null;
  head: SVGCircleElement | null;
  text: SVGTSpanElement | null;
}

/** The DOM nodes of one runner, created on first use: the frame listener moves them without a render. */
function runnerOf(all: Record<string, RunnerRefs>, id: string): RunnerRefs {
  return (all[id] ??= { bar: null, head: null, text: null });
}

export function Lanes({ md, ensemble, name, autoplay = false }: { md: MdBlock | null | undefined; ensemble: Ensemble; name: string; autoplay?: boolean }) {
  const { t, lang } = useLang();
  const [ref, width] = useWidth<HTMLDivElement>();
  const [boxRef, box] = useSize<HTMLDivElement>();
  const all = lanesOf(md, ensemble);
  // the benchmark proteins when the file names groups; the reference systems are in the scaling chart beside the lanes
  const lanes = all.some((lane) => lane.group === "benchmark") ? all.filter((lane) => lane.group === "benchmark") : all;
  const player = usePlayback(LANE_SECONDS, { name, autoplay: autoplay && lanes.length > 0 });
  const runners = useRef<Record<string, RunnerRefs>>({});
  const clockRef = useRef<HTMLSpanElement>(null);

  // ---- geometry: the lanes share the height of the box ----------------------------------------
  const top = 22;
  const bottom = 24;
  const laneH = Math.max(22, Math.min(64, box.height > 0 ? Math.floor((box.height - top - bottom - 8) / Math.max(1, lanes.length)) : 40));
  // below this a lane is one line of text: name and atoms side by side
  const compact = laneH < 48;
  const labelW = compact ? 136 : 122;
  const countW = 70;
  const resultW = 112;
  const trackW = Math.max(60, width - labelW - countW - resultW - 8);
  const mid = laneH / 2;
  const gapY = compact ? Math.max(4.5, Math.min(7, laneH / 4.6)) : 10;
  const bar = compact ? (laneH < 26 ? 5 : 6) : 8;
  const height = top + lanes.length * laneH + bottom;
  const key = (lane: Lane, arm: "off" | "on") => `${lane.system}|${arm}`;
  // one number of decimals for the whole column: those the largest distance needs, so the counts line up down the lanes
  const digits = lanes.length ? nsDigits(Math.max(...lanes.flatMap((lane) => [lane.nsOff, lane.nsOn]))) : 2;
  const ns = (value: number) => fixed(value, digits);

  useEffect(
    () =>
      player.onFrame((time) => {
        const share = time / LANE_SECONDS;
        if (clockRef.current) clockRef.current.textContent = clock(share * LANE_GPU_HOURS);
        for (const lane of lanes) {
          const length = Math.max(lane.nsOff, lane.nsOn);
          for (const arm of ["off", "on"] as const) {
            const done = (arm === "off" ? lane.nsOff : lane.nsOn) * share;
            const x = (done / length) * trackW;
            const own = runners.current[key(lane, arm)];
            own?.bar?.setAttribute("width", String(Math.max(0, x)));
            own?.head?.setAttribute("cx", String(x));
            if (own?.text) own.text.textContent = ns(done);
          }
        }
      }),
    // lanes is rebuilt on every render from md and ensemble; its content only changes with them
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [player, md, ensemble, trackW],
  );

  if (!lanes.length) {
    return (
      <div className="p-4">
        <Empty what={md ? t(`没有体系在 ${ensemble.toUpperCase()} 下两条路径都有结果。`, `No system has both arms under ${ensemble.toUpperCase()}.`) : t("结果目录里没有 demo2 的结果，所以没有跑道。", "No demo2 result in the results directory, so there is no lane to run.")} command="bash in_env.sh python demo2_md_on_off.py" />
      </div>
    );
  }
  const shown = player.ended;
  const hours = `${LANE_GPU_HOURS} h`;
  return (
    <div className="player flex h-full min-h-0 flex-col outline-none" role="group" tabIndex={0} onKeyDown={playerKeys(player)} aria-label={t("跑道。空格键：播放或暂停。R：从头播放。", "The lanes. Space bar: play or pause. R: restart.")}>
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2 border-b border-rule px-4 py-2">
        <Transport player={player} what={t("跑道", "the lanes")} speeds={[]} />
        <div className="flex items-baseline gap-2">
          <span className="label">{t("GPU 时间", "GPU time")}</span>
          <span ref={clockRef} className="readout text-[20px]">
            00:00:00
          </span>
          <span className="text-[11.5px] text-ink-3">{t(`每个选手 ${hours}`, `of ${hours} per runner`)}</span>
        </div>
        <span className="ml-auto text-[11.5px] text-ink-3">
          {ensemble.toUpperCase()} · {t(`${lanes.length} 条跑道`, `${lanes.length} ${lanes.length === 1 ? "lane" : "lanes"}`)}
        </span>
      </div>
      <div ref={boxRef} className="min-h-0 flex-1 overflow-hidden px-4 pt-2">
        <div ref={ref}>
          {width > 0 && (
            <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none overflow-visible" role="group" aria-label={t(`${ensemble.toUpperCase()} 下的跑道：每条路径在 ${hours} GPU 时间里模拟的纳秒数`, `Lanes under ${ensemble.toUpperCase()}: nanoseconds each arm simulates in ${hours} of GPU time`)}>
              <text className="axis-title" x={labelW} y={12}>
                {t(`距离 = ${hours} GPU 时间里模拟的 ns`, `distance = ns simulated in ${hours} of GPU time`)}
              </text>
              <text className="axis-title" x={width - 2} y={12} textAnchor="end">
                ON ÷ OFF
              </text>
              {lanes.map((lane, row) => {
                const y = top + row * laneH;
                const offShare = lane.nsOff / lane.nsOn;
                const slowerY = mid + (lane.nsOff <= lane.nsOn ? -gapY : gapY);
                const flags = lane.flagItems.map((flag) => flagText(flag, lang));
                return (
                  <g key={lane.system} transform={`translate(0,${y})`} role="img" aria-label={`${pick(lane.name, lang)}, ${int(lane.atoms)} atoms: OFF ${nsPerDay(lane.off)} ns/day, ON ${nsPerDay(lane.on)} ns/day, ${times(lane.speedup)}${flags.length ? `. ${t("带标记", "Flagged")}: ${flags.join("; ")}` : ""}`}>
                    {row > 0 && <line x1={0} x2={width} y1={0} y2={0} stroke="var(--grid)" />}
                    <text className="mark-label" x={2} y={compact ? mid : mid - 6} dy={compact ? "0.32em" : 0} style={{ fontWeight: 600, fill: "var(--ink)" }}>
                      {pick(lane.name, lang)}
                      {compact && isNum(lane.atoms) && (
                        <tspan className="axis-text" dx={7} style={{ fontWeight: 400 }}>
                          {int(lane.atoms)}
                        </tspan>
                      )}
                    </text>
                    {!compact && (
                      <text className="axis-text" x={2} y={mid + 10}>
                        {isNum(lane.atoms) ? `${int(lane.atoms)} ${t("原子", "atoms")}` : ""}
                      </text>
                    )}
                    <g transform={`translate(${labelW},0)`}>
                      {/* the end of the lane is the finish */}
                      <line x1={trackW} x2={trackW} y1={mid - gapY - bar} y2={mid + gapY + bar} stroke="var(--ink)" strokeWidth={1.5} />
                      <line x1={trackW + 3} x2={trackW + 3} y1={mid - gapY - bar} y2={mid + gapY + bar} stroke="var(--ink)" strokeWidth={1} strokeDasharray="2 2" />
                      {(["off", "on"] as const).map((arm) => {
                        const cy = mid + (arm === "off" ? -gapY : gapY);
                        const color = arm === "off" ? "var(--off)" : "var(--on)";
                        return (
                          <g key={arm}>
                            <line x1={0} x2={trackW} y1={cy} y2={cy} stroke="var(--grid)" strokeWidth={bar} />
                            <rect ref={(element) => void (runnerOf(runners.current, key(lane, arm)).bar = element)} x={0} y={cy - bar / 2} width={0} height={bar} fill={color} />
                            <circle ref={(element) => void (runnerOf(runners.current, key(lane, arm)).head = element)} cx={0} cy={cy} r={compact ? 5 : 6.5} fill={color} stroke="var(--surface)" strokeWidth={2} />
                            <text className="axis-text" x={trackW + countW} y={cy} dy="0.32em" textAnchor="end" style={{ fill: "var(--ink)" }}>
                              <tspan ref={(element) => void (runnerOf(runners.current, key(lane, arm)).text = element)}>0</tspan>
                              <tspan className="axis-text" dx={3}>
                                ns
                              </tspan>
                            </text>
                          </g>
                        );
                      })}
                      {/* at the finish: where the slower runner stands, as a share of the lane */}
                      {trackW >= 300 && (
                        <text className="at-finish mark-label" data-shown={shown} x={Math.min(trackW - 96, Math.min(offShare, 1 / offShare) * trackW + 12)} y={slowerY} dy="0.32em" style={{ fontSize: 11 }}>
                          {lane.nsOff <= lane.nsOn ? t(`OFF 跑到 ON 的 ${fixed(offShare * 100, 0)} %`, `OFF at ${fixed(offShare * 100, 0)} % of ON`) : t(`ON 跑到 OFF 的 ${fixed((1 / offShare) * 100, 0)} %`, `ON at ${fixed((1 / offShare) * 100, 0)} % of OFF`)}
                        </text>
                      )}
                    </g>
                    {/* the flag of a run is there from the start, at full strength: it never fades in with the result */}
                    {flags.length > 0 && <WarnGlyph x={width - resultW + 10} y={mid} size={13} title={`${t("数据质量标记", "Data-quality flags")}: ${flags.join("; ")}`} />}
                    {flags.length === 0 && lane.notes.length > 0 && <NoteGlyph x={width - resultW + 10} y={mid} size={11} title={lane.notes.map((note) => pick(note.text, lang)).join("; ")} />}
                    <g className="at-finish" data-shown={shown}>
                      <text className="mark-value" x={width - 2} y={compact ? mid : mid - 6} dy={compact ? "0.32em" : 0} textAnchor="end" style={{ fontSize: compact ? 14 : 18, fontWeight: 650 }}>
                        {times(lane.speedup)}
                      </text>
                      {!compact && lane.perRepeat && (
                        <text className="axis-text" x={width - 2} y={mid + 12} textAnchor="end">
                          {rangeText(lane.perRepeat)}
                        </text>
                      )}
                    </g>
                  </g>
                );
              })}
              {/* the dashed line through the slower runners' final marks */}
              {lanes.length > 1 && (
                <polyline
                  className="at-finish"
                  data-shown={shown}
                  points={lanes.map((lane, row) => `${labelW + Math.min(lane.nsOff / lane.nsOn, lane.nsOn / lane.nsOff) * trackW},${top + row * laneH + mid + (lane.nsOff <= lane.nsOn ? -gapY : gapY)}`).join(" ")}
                  fill="none"
                  stroke="var(--ink)"
                  strokeWidth={1}
                  strokeDasharray="3 3"
                />
              )}
              <text className="axis-text" x={labelW} y={height - 8}>
                {t("起点", "start")}
              </text>
              <text className="axis-text" x={labelW + trackW} y={height - 8} textAnchor="end">
                {t(`终点：${hours} 的 GPU 时间之后`, `finish: after ${hours} of GPU time`)}
              </text>
            </svg>
          )}
        </div>
      </div>
    </div>
  );
}
