/**
 * 03 Scaling, efficiency and GPU behaviour: the speedup against the atom count beside NVIDIA's
 * published range (neutral context), ns/day per watt of GPU board power, what the GPU of every
 * system ran at under load (core clock and board power of both arms), and the nvidia-smi traces of
 * one system (utilisation, power, temperature on one time axis, hovered together, the timed
 * section shaded).
 *
 * Where the GPU clocks are not locked (gpu_clocks_locked in the environment block of the result
 * file; upstream's own benchmarks lock them, see upstream/tests/gpu_clocks.py), the two arms need
 * not run at the same core clock. The figure prints both clocks with their ratio and the board
 * power of both arms, and its caption states what those numbers show in the result file at hand
 * (the counts that lowerPowerArm in lib/derive.ts gives for either arm, with the threshold
 * POWER_GAP); it names no cause. A clock difference is a note of a run, not a data-quality flag.
 *
 * Clock, power and temperature of an arm are, everywhere on the page, the median over the repeats
 * of each repeat's median (armGpu in lib/derive.ts): the numbers demo2's clock ratio is the
 * quotient of.
 */
import { useState } from "react";
import type { ReactNode } from "react";

import { Figure, TipGrid, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { LineChart } from "@/components/chart/LineChart";
import { RowChart } from "@/components/chart/RowChart";
import type { ChartRow } from "@/components/chart/RowChart";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { useLang } from "@/i18n";
import { ARMS, COLOR, CONTRACT, POWER_GAP, armGpu, groupedSystems, hasBothArms, lowerPowerArm, minMax, perWatt, systemName } from "@/lib/derive";
import { finite, fixed, int, isNum, times, withUnit } from "@/lib/format";
import { median, nearestIndex } from "@/lib/scale";
import type { Ensemble, Environment, GpuSummary, GpuTrace, MdBlock, MdSystem } from "@/lib/types";
import { bi, rangeText } from "@/lib/words";
import { Empty, Section, Status } from "./kit";
import { ScalingFigure, measuredSystems } from "./Throughput";

const TRACES = [
  { key: "utilization_pct", title: "GPU utilisation, %", zh: "GPU 利用率，%", unit: "%", digits: 0, zero: true },
  { key: "power_w", title: "power draw, W", zh: "整板功率，W", unit: "W", digits: 1, zero: true },
  { key: "temperature_c", title: "temperature, °C", zh: "温度，°C", unit: "°C", digits: 1, zero: false },
  { key: "clock_mhz", title: "core clock, MHz", zh: "核心频率，MHz", unit: "MHz", digits: 0, zero: false },
] as const;

/** [start, end] of the timed section on the trace's time axis, or null when the file does not record it. */
function timedWindow(gpu: GpuSummary | undefined): [number, number] | null {
  const [start, end] = gpu?.timed_window_s ?? [];
  return isNum(start) && isNum(end) && end > start ? [start, end] : null;
}

/** The share of the samples in the timed section that carry a throttle flag, as a whole percentage ("NN %"), or n/a. */
function throttleShare(gpu: GpuSummary | undefined): string {
  return isNum(gpu?.throttle_fraction_under_load) ? `${fixed(gpu.throttle_fraction_under_load * 100, 0)} %` : "n/a";
}

/**
 * The rows of the per-arm GPU summary: label, formatted value. `timed` says how "under load" was
 * decided for this file: the samples inside the timed section, or (a file without a window) the
 * samples with a utilisation of 50 % or more.
 */
function summaryRows(gpu: GpuSummary | undefined, timed: boolean, zh = false): [string, string][] {
  const load = zh ? (timed ? "计时段内" : "负载下") : timed ? "in the timed section" : "under load";
  const window = timedWindow(gpu);
  const clocks = isNum(gpu?.clock_mhz_p05) || isNum(gpu?.clock_mhz_max);
  const w = (cn: string, en: string) => (zh ? cn : en);
  return [
    ...(timed ? [[w("计时段在时间轴上的位置", "Timed section on the time axis"), window ? `${fixed(window[0], 1)} ${w("到", "to")} ${fixed(window[1], 1)} s` : "n/a"] as [string, string]] : []),
    [w(`${load}的功率，中位数`, `Power ${load}, median`), withUnit(fixed(gpu?.power_w_p50, 1), "W")],
    [w(`${load}的功率，p95`, `Power ${load}, p95`), withUnit(fixed(gpu?.power_w_p95, 1), "W")],
    [w(`${load}的利用率，中位数`, `Utilisation ${load}, median`), withUnit(fixed(gpu?.utilization_pct_p50, 0), "%")],
    [w(`${load}的温度，中位数`, `Temperature ${load}, median`), withUnit(fixed(gpu?.temperature_c_p50, 1), "°C")],
    [w("温度，全部采样里的最大值", "Temperature, maximum of all samples"), withUnit(fixed(gpu?.temperature_c_max, 1), "°C")],
    [w(`${load}的核心频率，中位数`, `Core clock ${load}, median`), withUnit(fixed(gpu?.clock_mhz_p50, 0), "MHz")],
    ...(clocks ? [[w(`${load}的核心频率，p05 · 最大值`, `Core clock ${load}, p05 · maximum`), `${withUnit(fixed(gpu?.clock_mhz_p05, 0), "MHz")} · ${withUnit(fixed(gpu?.clock_mhz_max, 0), "MHz")}`] as [string, string]] : []),
    [w(`${load}带降频标志的采样`, timed ? "Samples in the timed section with a throttle flag" : "Samples under load with a throttle flag"), throttleShare(gpu)],
    [w(timed ? "降频标志：计时段内 / 计时段外" : "降频标志：负载下 / 空闲", timed ? "Throttle flags in the timed section / outside it" : "Throttle flags under load / idle"), `${gpu?.throttle_flags_under_load_hex ?? "n/a"} / ${gpu?.throttle_flags_idle_hex ?? "n/a"}`],
    [w("显存占用，全部采样里的最大值", "Memory used, maximum of all samples"), withUnit(int(gpu?.memory_used_mib_max), "MiB")],
    [w(`采样数：全部（${load}）`, `Samples: all (${load})`), `${int(gpu?.samples)} (${int(gpu?.samples_under_load)})`],
    [w("因为不合理而丢弃的功率采样", "Power samples dropped as implausible"), int(gpu?.power_samples_dropped)],
  ];
}

function Traces({ system, ensemble, control }: { system: MdSystem; ensemble: Ensemble; control?: ReactNode }) {
  const { t, lang } = useLang();
  const [hoverX, setHoverX] = useState<number | null>(null);
  const run = system.runs?.[ensemble];
  const arms = ARMS.filter((a) => finite(run?.[a.key]?.gpu?.trace?.t_s).length > 1);
  const title = t(`计时过程中的 GPU：${systemName(system, lang)}，${ensemble.toUpperCase()}`, `GPU during the timed run: ${systemName(system, lang)}, ${ensemble.toUpperCase()}`);
  if (!arms.length) {
    return (
      <Empty what={t(`${systemName(system, lang)} 在 ${ensemble.toUpperCase()} 下没有 GPU 采样曲线。`, `No GPU trace for ${systemName(system, lang)} under ${ensemble.toUpperCase()}.`)}>
        {t("采样曲线来自 demo 运行期间的 nvidia-smi；nvidia-smi 不可用或这次测量没有做时就没有。", "The trace comes from nvidia-smi while the demo runs; it is absent when nvidia-smi is unavailable or the run was not measured.")}
      </Empty>
    );
  }
  const trace = (key: "off" | "on"): GpuTrace => run?.[key]?.gpu?.trace ?? {};
  const at = (key: "off" | "on", column: keyof GpuTrace, x: number) => {
    const i = nearestIndex(trace(key).t_s ?? [], x);
    return i >= 0 ? trace(key)[column]?.[i] : null;
  };
  // the clock is drawn only when a file records it in its trace
  const shown = TRACES.filter((column) => arms.some((a) => finite(trace(a.key)[column.key]).length > 1));
  const longest = arms.reduce((a, b) => (finite(trace(a.key).t_s).length >= finite(trace(b.key).t_s).length ? a : b));
  const table: TableSpec = {
    head: [t("路径", "Arm"), "t, s", ...shown.map((column) => (lang === "zh" ? column.zh : column.title))],
    rows: arms.flatMap((a) => (trace(a.key).t_s ?? []).map((time, i) => [a.label, fixed(time, 1), ...shown.map((column) => fixed(trace(a.key)[column.key]?.[i], column.digits))])),
  };
  // the timed section of each arm, on its own clock: the samples inside it are the ones the statistics use
  const windows = arms.map((a) => ({ arm: a, window: timedWindow(run?.[a.key]?.gpu) })).filter((w): w is { arm: (typeof arms)[number]; window: [number, number] } => w.window !== null);
  const timed = windows.length > 0;
  const capped = arms.filter((a) => isNum(run?.[a.key]?.gpu?.throttle_fraction_under_load));
  return (
    <Figure
      title={title}
      subtitle={
        <span className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <span className="min-w-0 flex-1">
            {t(
              `取最接近中位数的那次重复的 nvidia-smi 采样；时间从该次运行的第一个采样算起${timed ? "。阴影和上方的括线：各路径的计时段" : ""}`,
              `nvidia-smi samples of the repeat nearest the median; time counts from the first sample of that run, while its Context is still being built${timed ? ". Shaded, with a bracket on top: the timed section of each arm" : ""}`,
            )}
          </span>
          {control && <span className="no-print">{control}</span>}
        </span>
      }
      legend={[
        ...arms.map((a) => ({ label: t(a.longZh, a.long), color: a.color, shape: "line" as const })),
        ...(timed ? [{ label: t("计时段：下面的统计只用这段里的采样", "timed section: the samples the statistics below use"), color: COLOR.muted, shape: "band" as const }] : []),
      ]}
      table={table}
      noteZh={`两次运行不是同时进行的：每条路径有自己的时钟，快的一条更早跑完。${timed ? "阴影之前是建立 Context、首次使用和预热；功率、利用率、温度和频率的统计只算阴影里的采样（其中第一个除外）。" : "这个结果文件没有记录计时段，所以利用率在 50 % 以上的采样算作“负载下”。"}功率曲线上的缺口是因为读数不合理（0 到 300 W 之外）而丢弃的采样。${capped.length ? `计时段内带降频标志的采样：${capped.map((a) => `${a.label} ${throttleShare(run?.[a.key]?.gpu)}`).join("，")}（达到 ${fixed(CONTRACT.throttledFraction * 100, 0)} % 就算被降频）。` : "这个文件没有记录被降频采样的比例；降频标志在表里。"}`}
      note={
        <span className="flex flex-col gap-1.5">
          <span>
            The two runs are not simultaneous: each arm has its own clock, and the faster arm finishes its blocks sooner.{" "}
            {timed
              ? "Before the shaded span the arm builds its Context, makes its first use and warms up; the power, utilisation, temperature and clock statistics count only the samples inside it (the first of them excepted)."
              : "This result file records no timed section, so its statistics count a sample as under load at a utilisation of 50 % or more."}{" "}
            A gap in a power line is a reading that was dropped as implausible (outside 0 to 300 W).
          </span>
          {capped.length > 0 ? (
            <Status kind="none">
              samples in the timed section that carry a throttle flag: {capped.map((a) => `${a.label} ${throttleShare(run?.[a.key]?.gpu)}`).join(", ")} (counted as throttled from{" "}
              {fixed(CONTRACT.throttledFraction * 100, 0)} % on). The clocks and the board power of both arms are in the table and in the figure above.
            </Status>
          ) : (
            <Status kind="none">this file records no share of throttled samples; its throttle flags are in the table</Status>
          )}
        </span>
      }
    >
      {(width) => {
        const columns = width >= 1180 && shown.length > 3 ? 4 : width >= 900 ? Math.min(3, shown.length) : 1;
        const each = Math.floor((width - (columns - 1) * 20) / columns);
        return (
          <div className="space-y-4">
            <div className="flex flex-wrap gap-x-5 gap-y-2">
              {shown.map((column) => (
                <LineChart
                  key={column.key}
                  width={each}
                  height={210}
                  series={arms.map((a) => ({ key: a.key, label: a.label, color: a.color, x: trace(a.key).t_s ?? [], y: trace(a.key)[column.key] ?? [] }))}
                  xBands={windows.map((w) => ({ x0: w.window[0], x1: w.window[1], color: w.arm.color }))}
                  xTitle={t("时间，s", "time, s")}
                  yTitle={lang === "zh" ? column.zh : column.title}
                  yZero={column.zero}
                  hoverX={hoverX}
                  onHover={setHoverX}
                  ariaLabel={`${column.title} over time for the OFF and the ON run`}
                  renderTip={(x) => (
                    <>
                      <TipTitle>t = {fixed(x, 1)} s</TipTitle>
                      <TipGrid
                        head={arms.map((a) => ({ label: a.label, color: a.color }))}
                        rows={[
                          ...shown.map((row) => [lang === "zh" ? row.zh : row.title, ...arms.map((a) => fixed(at(a.key, row.key, x), row.digits))] as [string, ...string[]]),
                          ...(timed
                            ? [
                                [
                                  t("在计时段内", "inside the timed section"),
                                  ...arms.map((a) => {
                                    const window = timedWindow(run?.[a.key]?.gpu);
                                    const last = finite(trace(a.key).t_s).at(-1);
                                    // past the last sample of an arm there is nothing to be inside of
                                    return !window || !isNum(last) || x > last ? "n/a" : x >= window[0] && x <= window[1] ? t("是", "yes") : t("否", "no");
                                  }),
                                ] as [string, ...string[]],
                              ]
                            : []),
                        ]}
                      />
                    </>
                  )}
                />
              ))}
            </div>
            <table className="w-full border-collapse text-[12.5px]">
              <thead>
                <tr>
                  <th className="label border-b border-rule py-1.5 text-left font-normal">{t("同一次运行的统计", "Summary of the same run")}</th>
                  {arms.map((a) => (
                    <th key={a.key} className="label border-b border-rule py-1.5 pl-4 text-right font-normal">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px]" style={{ background: a.color }} />
                      {a.label}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {summaryRows(run?.[longest.key]?.gpu, timed, lang === "zh").map(([label], i) => (
                  <tr key={label} className="border-b border-grid hover:bg-surface-2">
                    <td className="py-1 text-ink-2">{label}</td>
                    {arms.map((a) => (
                      <td key={a.key} className="num py-1 pl-4 text-right text-ink">
                        {summaryRows(run?.[a.key]?.gpu, timed, lang === "zh")[i]?.[1] ?? "n/a"}
                      </td>
                    ))}
                  </tr>
                ))}
                {isNum(run?.clock_ratio_on_over_off) && (
                  <tr className="border-b border-grid hover:bg-surface-2">
                    <td className="py-1 text-ink-2">
                      {t(
                        `核心频率 ON ÷ OFF，各次重复中位数之比（相差超过 ${fixed(CONTRACT.clockMismatch * 100, 0)} % 记为这次测量的备注）；上面各行是这一次重复自己的统计`,
                        `Core clock, ON ÷ OFF, of the medians over the repeats (a difference of more than ${fixed(CONTRACT.clockMismatch * 100, 0)} % is recorded as a note of the run); the rows above are the statistics of this one repeat`,
                      )}
                    </td>
                    <td colSpan={arms.length} className="num py-1 pl-4 text-right text-ink">
                      {fixed(run.clock_ratio_on_over_off, 3)}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        );
      }}
    </Figure>
  );
}

function PerWatt({ md, ensemble }: { md: MdBlock; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  const systems = measuredSystems(md, ensemble);
  const rows: ChartRow[] = systems
    .filter((s) => isNum(perWatt(s.runs?.[ensemble]?.off)) && isNum(perWatt(s.runs?.[ensemble]?.on)))
    .map((system) => {
      const off = system.runs?.[ensemble]?.off;
      const on = system.runs?.[ensemble]?.on;
      const ratio = (perWatt(on) as number) / (perWatt(off) as number);
      return {
        id: systemName(system, lang),
        label: systemName(system, lang),
        sub: `${int(system.n_atoms)} ${t("原子", "atoms")}`,
        connect: true,
        points: [
          { key: "off", value: perWatt(off), color: COLOR.off },
          { key: "on", value: perWatt(on), color: COLOR.on },
        ],
        result: times(ratio),
        tip: (
          <>
            <TipTitle>
              {systemName(system, lang)} · {ensemble.toUpperCase()}
            </TipTitle>
            <TipGrid
              head={ARMS.map((a) => ({ label: a.label, color: a.color }))}
              rows={[
                [t("每瓦整板功率的 ns/day", "ns/day per watt of board power"), fixed(perWatt(off), 2), fixed(perWatt(on), 2)],
                [t("GPU 整板功率，各次重复的中位数，W", "GPU board power, median over the repeats, W"), fixed(armGpu(off).powerW, 1), fixed(armGpu(on).powerW, 1)],
                [t("核心频率，各次重复的中位数，MHz", "core clock, median over the repeats, MHz"), int(armGpu(off).clockMhz), int(armGpu(on).clockMhz)],
              ]}
            />
            <TipRow color={COLOR.ink} value={times(ratio)} label="ON ÷ OFF" />
          </>
        ),
      };
    });
  if (!rows.length) return <Empty what={t("这个数据集里没有功率读数，所以没有每瓦吞吐量。", "No power reading in this data set, so no throughput per watt.")} />;
  const perRepeat = systems.some((s) => isNum(s.runs?.[ensemble]?.on?.ns_per_day_per_gpu_board_watt));
  const table: TableSpec = {
    head: [t("体系", "System"), t("原子数", "Atoms"), "OFF ns/day/W", "ON ns/day/W", "ON ÷ OFF (×)", t("OFF 功率，W", "OFF power, W"), t("ON 功率，W", "ON power, W")],
    rows: systems.map((s) => {
      const off = s.runs?.[ensemble]?.off;
      const on = s.runs?.[ensemble]?.on;
      const ratio = isNum(perWatt(on)) && isNum(perWatt(off)) ? (perWatt(on) as number) / (perWatt(off) as number) : null;
      return [systemName(s, lang), int(s.n_atoms), fixed(perWatt(off), 2), fixed(perWatt(on), 2), fixed(ratio, 2), fixed(armGpu(off).powerW, 1), fixed(armGpu(on).powerW, 1)];
    }),
  };
  return (
    <Figure
      title={t(`每瓦 GPU 整板功率的吞吐量，${ensemble.toUpperCase()}`, `Throughput per watt of GPU board power, ${ensemble.toUpperCase()}`)}
      subtitle={
        perRepeat
          ? t("各次重复的（中位 ns/day ÷ 计时段内的中位整板功率）的中位数；整板功率含待机功耗，机器的其余部分没有计量", "median over the repeats of (a repeat's median ns/day ÷ its median board power in the timed section); the board power includes the idle draw, the rest of the machine is not metered")
          : t("ns/day 除以一次重复的中位 GPU 功率；只算 GPU 整板，机器的其余部分没有计量", "ns/day divided by the median GPU power draw of one repeat; GPU board only, the rest of the machine is not metered")
      }
      legend={ARMS.map((a) => ({ label: t(a.longZh, a.long), color: a.color, shape: "dot" as const }))}
      table={table}
    >
      {(width) => <RowChart width={width} rows={rows} xTitle={t("每瓦整板功率的 ns/day，对数轴", "ns/day per watt of GPU board power, log scale")} format={(v) => fixed(v, v < 10 ? 1 : 0)} resultTitle="ON ÷ OFF" rowHeight={rows.length > 9 ? 30 : 38} />}
    </Figure>
  );
}

/** What the GPU of every system ran at under load: the core clock of both arms, with the board power beside it. */
function ClockFigure({ md, ensemble }: { md: MdBlock; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  // clock, power and temperature of an arm: the median over the repeats of each repeat's median (armGpu), the numbers demo2's ratio is the quotient of
  const gpu = (system: MdSystem, key: "off" | "on") => armGpu(system.runs?.[ensemble]?.[key]);
  const typical = (system: MdSystem, key: "off" | "on") => system.runs?.[ensemble]?.[key]?.gpu;
  const systems = measuredSystems(md, ensemble).filter((s) => isNum(gpu(s, "off").clockMhz) && isNum(gpu(s, "on").clockMhz));
  if (!systems.length) return null;
  const perRepeat = systems.every((s) => gpu(s, "off").perRepeat && gpu(s, "on").perRepeat);
  // the ratio as demo2 records it; a file without it gets the quotient of the two clocks printed beside it
  const ratioOf = (system: MdSystem): number | null => {
    const recorded = system.runs?.[ensemble]?.clock_ratio_on_over_off;
    const [off, on] = [gpu(system, "off").clockMhz, gpu(system, "on").clockMhz];
    return isNum(recorded) ? recorded : isNum(off) && isNum(on) && off > 0 ? on / off : null;
  };
  const rows: ChartRow[] = systems.map((system) => {
    const ratio = ratioOf(system);
    const [off, on] = [gpu(system, "off"), gpu(system, "on")];
    return {
      id: systemName(system, lang),
      label: systemName(system, lang),
      sub: `${int(system.n_atoms)} ${t("原子", "atoms")}`,
      connect: true,
      points: [
        { key: "off", value: off.clockMhz, color: COLOR.off },
        { key: "on", value: on.clockMhz, color: COLOR.on },
      ],
      result: isNum(ratio) ? fixed(ratio, 3) : undefined,
      resultSub: isNum(off.powerW) && isNum(on.powerW) ? `${fixed(off.powerW, 0)} / ${fixed(on.powerW, 0)} W` : undefined,
      tip: (
        <>
          <TipTitle>
            {systemName(system, lang)} · {ensemble.toUpperCase()}
          </TipTitle>
          <TipGrid
            head={ARMS.map((a) => ({ label: a.label, color: a.color }))}
            rows={[
              [t("核心频率，MHz", "core clock, MHz"), int(off.clockMhz), int(on.clockMhz)],
              [t("整板功率，W", "board power, W"), fixed(off.powerW, 1), fixed(on.powerW, 1)],
              [t("温度，°C", "temperature, °C"), fixed(off.temperatureC, 1), fixed(on.temperatureC, 1)],
              [t("利用率，%", "utilisation, %"), fixed(off.utilizationPct, 0), fixed(on.utilizationPct, 0)],
              [t("带降频标志的采样（最接近中位数的那次重复）", "samples with a throttle flag (the repeat nearest the median)"), throttleShare(typical(system, "off")), throttleShare(typical(system, "on"))],
            ]}
          />
          {isNum(ratio) && <TipRow color={COLOR.ink} value={fixed(ratio, 3)} label={t("核心频率 ON ÷ OFF", "core clock, ON ÷ OFF")} />}
        </>
      ),
    };
  });
  const power = (key: "off" | "on") => median(systems.map((s) => gpu(s, key).powerW));
  const ratios = minMax(systems.map(ratioOf));
  // The systems in which an arm's samples carry a throttle flag, counted for both arms with one rule
  // (demo2's: at least throttledFraction of the samples in the timed section, in the repeat nearest
  // the median). Naming one arm alone would read as if only that arm were throttled.
  const cappedIn = (key: "off" | "on") => systems.filter((s) => (typical(s, key)?.throttle_fraction_under_load ?? 0) >= CONTRACT.throttledFraction);
  const [cappedOff, cappedOn] = [cappedIn("off"), cappedIn("on")];
  const sameSystems = cappedOff.length === cappedOn.length && cappedOff.every((s) => cappedOn.includes(s));
  const share = fixed(CONTRACT.throttledFraction * 100, 0);
  const cappedText =
    cappedOff.length + cappedOn.length === 0
      ? null
      : sameSystems
        ? bi(
            `${systems.length} 个体系里有 ${cappedOn.length} 个，两条路径的采样都带降频标志（计时段内至少 ${share} % 的采样带标志才算）。`,
            `The samples of both arms in ${cappedOn.length} of ${systems.length} systems carry a throttle flag (counted from ${share} % of the samples in the timed section).`,
          )
        : bi(
            `${systems.length} 个体系里，OFF 的采样在 ${cappedOff.length} 个、ON 的采样在 ${cappedOn.length} 个体系里带降频标志（计时段内至少 ${share} % 的采样带标志才算）。`,
            `The samples of OFF in ${cappedOff.length} and of ON in ${cappedOn.length} of ${systems.length} systems carry a throttle flag (counted from ${share} % of the samples in the timed section).`,
          );
  const limit = md.environment?.gpu_limits?.power_limit_w;
  // counted from the result file, the same way for either arm: the systems in which one arm draws more than POWER_GAP less board power than the other (lowerPowerArm in lib/derive.ts); "the same" is said only of the rest
  const lowerIn = (arm: "off" | "on") => systems.filter((s) => lowerPowerArm(s.runs?.[ensemble])?.arm === arm);
  const [offLower, onLower] = [lowerIn("off"), lowerIn("on")];
  const samePower = systems.filter((s) => lowerPowerArm(s.runs?.[ensemble])?.arm === "same").length;
  const gap = fixed(POWER_GAP * 100, 0);
  const stat = perRepeat ? t("各次重复的中位数（每次重复取计时段内采样的中位数）", "median over the repeats of each repeat's median in the timed section") : t("最接近中位数的那次重复，计时段内采样的中位数", "median of the samples in the timed section of the repeat nearest the median");
  const table: TableSpec = {
    head: [t("体系", "System"), t("原子数", "Atoms"), t("频率 OFF，MHz", "Clock OFF, MHz"), t("频率 ON，MHz", "Clock ON, MHz"), t("频率 ON ÷ OFF", "Clock ON ÷ OFF"), t("功率 OFF，W", "Power OFF, W"), t("功率 ON，W", "Power ON, W"), t("温度 OFF，°C", "Temp. OFF, °C"), t("温度 ON，°C", "Temp. ON, °C"), t("利用率 OFF，%", "Utilisation OFF, %"), t("利用率 ON，%", "Utilisation ON, %")],
    rows: systems.map((s) => {
      const [off, on] = [gpu(s, "off"), gpu(s, "on")];
      return [systemName(s, lang), int(s.n_atoms), int(off.clockMhz), int(on.clockMhz), fixed(ratioOf(s), 3), fixed(off.powerW, 1), fixed(on.powerW, 1), fixed(off.temperatureC, 1), fixed(on.temperatureC, 1), fixed(off.utilizationPct, 0), fixed(on.utilizationPct, 0)];
    }),
  };
  const names = (list: MdSystem[]) => list.map((s) => systemName(s, lang)).join(lang === "zh" ? "、" : ", ");
  return (
    <Figure
      title={t("负载下 GPU 跑在什么状态：两条路径的核心频率", "What the GPU ran at under load: core clock of both arms")}
      subtitle={t(`核心频率，MHz：${stat}；右端是 ON ÷ OFF，其下是两条路径的整板功率`, `core clock, MHz: ${stat}; at the right ON ÷ OFF, under it the board power of the two arms`)}
      legend={ARMS.map((a) => ({ label: t(a.longZh, a.long), color: a.color, shape: "dot" as const }))}
      table={table}
      noteZh={`${isNum(power("off")) && isNum(power("on")) ? `这 ${systems.length} 个体系整板功率的中位数是 OFF ${fixed(power("off"), 1)} W、ON ${fixed(power("on"), 1)} W；` : ""}${ratios ? `核心频率 ON ÷ OFF 在 ${rangeText(ratios, 3)} 之间。` : ""}${offLower.length ? `其中 ${offLower.length} 个体系（${names(offLower)}）OFF 的整板功率比 ON 低 ${gap} % 以上。` : ""}${onLower.length ? `其中 ${onLower.length} 个体系（${names(onLower)}）ON 的整板功率比 OFF 低 ${gap} % 以上。` : ""}${samePower === systems.length ? `所有体系里两条路径的整板功率都相同（相差不到 ${gap} %）。` : samePower > 0 ? `另有 ${samePower} 个体系两条路径的整板功率相同（相差不到 ${gap} %）。` : ""}${cappedText ? cappedText.zh : ""}${isNum(limit) ? `nvidia-smi 报告的功率上限是 ${fixed(limit, 0)} W。` : "nvidia-smi 没有给出这块 GPU 的功率上限（N/A）。"}${md.environment?.gpu_clocks_locked === true ? "频率已锁定（gpu_clocks_locked = true）" : md.environment?.gpu_clocks_locked === false ? "频率没有锁定（gpu_clocks_locked = false）" : "结果文件没有记录频率是否锁定"}；相差超过 ${fixed(CONTRACT.clockMismatch * 100, 0)} % 时 demo2 把它记为这次测量的备注，不是数据质量标记。换一种频率设置，这个比值可能不同。`}
      note={
        <>
          {isNum(power("off")) && isNum(power("on")) ? `Over these ${systems.length} systems the median board power is ${fixed(power("off"), 1)} W with OFF and ${fixed(power("on"), 1)} W with ON` : "Both arms draw their power"}
          {ratios ? `, and the core clock of ON is ${rangeText(ratios, 3)} times that of OFF` : ""}.{" "}
          {offLower.length ? `In ${offLower.length} of them (${names(offLower)}) the OFF arm draws more than ${gap} % less board power than the ON arm. ` : ""}
          {onLower.length ? `In ${onLower.length} of them (${names(onLower)}) the ON arm draws more than ${gap} % less board power than the OFF arm. ` : ""}
          {samePower === systems.length ? `In all of them both arms draw the same board power (within ${gap} %).` : samePower > 0 ? `In ${samePower} of them both arms draw the same board power (within ${gap} %).` : ""}
          {cappedText ? <span data-throttle-count>{` ${cappedText.en}`}</span> : ""} {isNum(limit) ? `nvidia-smi reports a power limit of ${fixed(limit, 0)} W. ` : "nvidia-smi reports no power limit for this GPU (N/A). "}
          {md.environment?.gpu_clocks_locked === true ? "The clocks were locked (gpu_clocks_locked = true)" : md.environment?.gpu_clocks_locked === false ? "The clocks were not locked (gpu_clocks_locked = false)" : "The result file does not record whether the clocks were locked"}; demo2 records a clock
          difference of more than {fixed(CONTRACT.clockMismatch * 100, 0)} % as a note of the run, not as a data-quality flag. With the clocks set otherwise the ratio can differ.
        </>
      }
    >
      {(width) => <RowChart width={width} rows={rows} scale="linear" xTitle={t("核心频率，MHz", "core clock, MHz")} format={(v) => int(v)} resultTitle={t("ON ÷ OFF · 功率", "ON ÷ OFF · power")} rowHeight={rows.length > 9 ? 34 : 40} />}
    </Figure>
  );
}

/** What nvidia-smi says the GPU may do, and whether its clocks were locked: one line of the section lead. */
function limitsText(env: Environment | null | undefined, zh = false): string | null {
  const limits = env?.gpu_limits;
  const parts = [
    isNum(limits?.power_limit_w) ? (zh ? `功率上限 ${fixed(limits.power_limit_w, 0)} W` : `power limit ${fixed(limits.power_limit_w, 0)} W`) : null,
    isNum(limits?.clock_max_graphics_mhz) ? (zh ? `核心频率上限 ${int(limits.clock_max_graphics_mhz)} MHz` : `maximum core clock ${int(limits.clock_max_graphics_mhz)} MHz`) : null,
    isNum(limits?.clock_max_memory_mhz) ? (zh ? `显存频率上限 ${int(limits.clock_max_memory_mhz)} MHz` : `maximum memory clock ${int(limits.clock_max_memory_mhz)} MHz`) : null,
    env?.gpu_clocks_locked === false ? (zh ? "频率没有锁定" : "clocks not locked") : env?.gpu_clocks_locked === true ? (zh ? "频率已锁定" : "clocks locked") : null,
  ].filter(Boolean);
  return parts.length ? parts.join(zh ? "，" : ", ") : null;
}

export function ScalingAndGpu({ md, ensemble }: { md: MdBlock | null | undefined; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  const systems = measuredSystems(md, ensemble);
  // the trace on show: a benchmark protein in the middle of the size range by default
  const [picked, setPicked] = useState<string | null>(null);
  const preferred = groupedSystems(md)[0]?.systems.filter((s) => hasBothArms(s.runs?.[ensemble])) ?? [];
  const fallback = preferred[Math.floor(preferred.length / 2)] ?? systems[0];
  const system = systems.find((s) => systemName(s) === picked) ?? fallback;
  const limits = limitsText(md?.environment, lang === "zh");
  return (
    <Section
      id="scaling"
      no="03"
      title={t("规模、能效与 GPU 行为", "Scaling, efficiency, GPU behaviour")}
      lead={
        <>
          {t(
            "加速比随体系大小的变化、每瓦的吞吐量，以及计时过程中 GPU 在做什么。GPU 的频率随温度和功耗变化，所以每个计时结果都和当时 GPU 的状态一起记录。",
            "Speedup against system size, throughput per watt, and what the GPU was doing while it was timed. A GPU changes its clocks with temperature and power, so every timing is recorded together with the state of the GPU.",
          )}
          {limits ? t(` nvidia-smi 对这块 GPU 的报告：${limits}。`, ` nvidia-smi reports for this GPU: ${limits}.`) : ""}
        </>
      }
    >
      <ScalingFigure md={md} ensemble={ensemble} />
      {md && (
        <div className="grid gap-5 xl:grid-cols-2 xl:items-start">
          <PerWatt md={md} ensemble={ensemble} />
          <ClockFigure md={md} ensemble={ensemble} />
        </div>
      )}
      {md && system ? (
        <Traces
          system={system}
          ensemble={ensemble}
          control={
            <span className="flex items-center gap-2">
              <span id="gpu-system" className="label">
                {t("体系", "System")}
              </span>
              <Select value={systemName(system)} onValueChange={setPicked}>
                <SelectTrigger aria-labelledby="gpu-system" className="h-8 w-[190px]">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {systems.map((s) => (
                    <SelectItem key={systemName(s)} value={systemName(s)}>
                      {systemName(s, lang)} · {int(s.n_atoms)}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </span>
          }
        />
      ) : (
        !md && <Empty what={t("结果目录里没有 demo2 的结果。", "No demo2 result in the results directory.")} command="bash in_env.sh python demo2_md_on_off.py" />
      )}
    </Section>
  );
}
