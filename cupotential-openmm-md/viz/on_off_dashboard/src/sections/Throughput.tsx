/**
 * 02 MD throughput: ns/day of both arms per system for the selected ensemble, in the groups the
 * result file gives them (the benchmark proteins first, by atom count, then the reference
 * systems): median, bounds named by their kind, every timed block, the range of the single
 * repeats, and the flags and notes of every run where its numbers are. Then every single repeat
 * as a table. The scaling figure (speedup against atom count beside NVIDIA's published range)
 * lives here too and is shown by section 03 and by the story.
 */
import { DataTable, Figure, TipFlags, TipGrid, TipRow, TipTitle } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { LineChart } from "@/components/chart/LineChart";
import type { LineSeries } from "@/components/chart/LineChart";
import { RowChart } from "@/components/chart/RowChart";
import type { ChartRow, SpreadLane } from "@/components/chart/RowChart";
import { pick, useLang } from "@/i18n";
import { ARMS, COLOR, PUBLISHED, armBounds, blockCount, blockSteps, boundsKinds, boundsWords, contextSeconds, flagShort, flagText, groupedSystems, hasBothArms, minMax, runFlagItems, runNotes, sortedSystems, speedupPoints, systemName } from "@/lib/derive";
import type { RunFlag } from "@/lib/derive";
import { compactAtoms, finite, fixed, int, isNum, nsPerDay, times, yesNo } from "@/lib/format";
import { mdBlockFlags } from "@/lib/quality";
import type { Arm, Ensemble, MdBlock, MdSystem, PluginConvolution, QuietCheck } from "@/lib/types";
import { rangeText } from "@/lib/words";
import { Empty, FlagList, FlagTag, Section, Status } from "./kit";

/** Deviations of an arm's timed blocks from its median, in percent, over its bounds. */
function spreadLane(key: string, color: string, arm: Arm): SpreadLane {
  const median = arm.ns_per_day as number;
  const pct = (v: number) => (v / median - 1) * 100;
  const { low, high } = armBounds(arm);
  return { key, color, deviations: finite(arm.blocks_ns_per_day).map(pct), low: isNum(low) ? pct(low) : null, high: isNum(high) ? pct(high) : null };
}

/** Why a system has no row of marks, in the words of the result file. */
function missingReason(system: MdSystem, ensemble: Ensemble, zh = false): string | undefined {
  if (system.skipped) return `${zh ? "跳过：" : "skipped: "}${system.skipped}`;
  if (system.refusals?.[ensemble]) return `${zh ? "cuPotential 拒绝：" : "cuPotential refused: "}${system.refusals[ensemble]}`;
  if (system.errors?.[ensemble]) return `${zh ? "ON 失败：" : "ON failed: "}${system.errors[ensemble]}`;
  if (!hasBothArms(system.runs?.[ensemble])) return zh ? `${ensemble.toUpperCase()} 下没有测量` : `not measured under ${ensemble.toUpperCase()}`;
  return undefined;
}

/** "3,000" or "3,000–6,000": the steps per timed block of an arm over its repeats. */
function stepsText(arm: Arm): string {
  const span = minMax(blockSteps(arm));
  return span ? (span[0] === span[1] ? int(span[0]) : `${int(span[0])}–${int(span[1])}`) : "n/a";
}

/** "potential A · energy B · both C", with A, B, C the plugin's own backend names (compact, cuFFT): which reciprocal-space backend the plugin picked. */
export function convolutionText(convolution: PluginConvolution | null | undefined, zh = false): string {
  if (!convolution) return "n/a";
  // the three kinds of evaluation the plugin picks a backend for; the backend names (compact, cuFFT) are the plugin's own
  const picks = [
    [zh ? "只算势" : "potential", convolution.potential],
    [zh ? "只算能量" : "energy", convolution.energy],
    [zh ? "两者" : "both", convolution.both],
  ].filter(([, value]) => value);
  return picks.length ? picks.map(([name, value]) => `${name} ${value}`).join(" · ") : "n/a";
}

/** "quiet" / "in use" / "unknown" for one quiet-GPU check, with the wait when there was one. */
function quietText(check: QuietCheck | undefined, zh = false): string {
  if (!check) return "n/a";
  const state = check.quiet === true ? (zh ? "空闲" : "quiet") : check.quiet === false ? (zh ? "被占用" : "in use") : zh ? "未知" : "unknown";
  return isNum(check.waited_s) && check.waited_s > 0 ? (zh ? `${state}，等了 ${fixed(check.waited_s, 0)} s` : `${state}, waited ${fixed(check.waited_s, 0)} s`) : state;
}

/** Every single repeat of the selected ensemble as a table: what a reader needs to judge a median for themselves. */
function RepeatsTable({ md, ensemble }: { md: MdBlock; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  const rows: (string | number)[][] = [];
  for (const system of groupedSystems(md).flatMap((group) => group.systems)) {
    const run = system.runs?.[ensemble];
    for (const arm of ARMS) {
      const data = run?.[arm.key];
      (data?.repeats ?? []).forEach((repeat, index) => {
        rows.push([
          systemName(system, lang),
          arm.label,
          String(index + 1),
          isNum(repeat.order_position) ? int(repeat.order_position + 1) : "n/a",
          nsPerDay(repeat.ns_per_day),
          isNum(repeat.spread_pct) ? fixed(repeat.spread_pct, 2) : "n/a",
          isNum(run?.speedup_per_repeat?.[index]) ? fixed(run.speedup_per_repeat[index], 2) : "n/a",
          `${int(repeat.n_blocks)} × ${int(repeat.block_steps)}`,
          fixed(repeat.context_seconds, 2),
          fixed(repeat.first_use_seconds, 2),
          fixed(repeat.warmup_seconds, 2),
          repeat.disturbed === true ? t("是", "yes") : repeat.disturbed === false ? t("否", "no") : t("未知", "unknown"),
          `${quietText(repeat.gpu_quiet_check?.before, lang === "zh")} / ${quietText(repeat.gpu_quiet_check?.after, lang === "zh")}`,
          fixed(repeat.host?.cpu_canary_ratio, 2),
          int(repeat.gpu?.clock_mhz_p50),
          fixed(repeat.gpu?.power_w_p50, 1),
          fixed(repeat.gpu?.temperature_c_p50, 1),
          isNum(repeat.gpu?.throttle_fraction_under_load) ? `${fixed(repeat.gpu.throttle_fraction_under_load * 100, 0)} %` : "n/a",
          arm.key === "on" ? convolutionText(repeat.plugin_convolution, lang === "zh") : "",
        ]);
      });
    }
  }
  if (!rows.length) return null;
  const table: TableSpec = {
    head: [
      t("体系", "System"),
      t("路径", "Arm"),
      t("重复", "Repeat"),
      t("在顺序里的位置", "Position in the order"),
      t("ns/day，本次各块的中位数", "ns/day, median of its blocks"),
      t("块散布，%", "Block spread, %"),
      t("本次重复的 ON ÷ OFF", "ON ÷ OFF of this repeat"),
      t("块数 × 步数", "Blocks × steps"),
      "Context, s",
      t("首次使用，s", "First use, s"),
      t("预热，s", "Warm-up, s"),
      t("GPU 被占用", "GPU shared"),
      t("空闲检查：之前 / 之后", "Quiet check before / after"),
      t("CPU 探针，× 最快值", "CPU canary, × fastest"),
      t("频率 p50，MHz", "Clock p50, MHz"),
      t("功率 p50，W", "Power p50, W"),
      t("温度 p50，°C", "Temp. p50, °C"),
      t("带降频标志的采样", "Samples with a throttle flag"),
      t("插件选的卷积方式", "Plugin convolution picked"),
    ],
    rows,
  };
  return (
    <details className="panel group">
      <summary className="flex cursor-pointer list-none flex-wrap items-baseline justify-between gap-x-4 gap-y-1 px-4 py-3 marker:content-none">
        <span className="text-[15px] font-semibold text-ink">
          {t(`每一次重复，${ensemble.toUpperCase()}`, `Every repeat, ${ensemble.toUpperCase()}`)} <span className="font-normal text-ink-3">· {t(`${rows.length} 次测量，按 demo2 的记录`, `${rows.length} measurements, as demo2 recorded them`)}</span>
        </span>
        <span className="label no-print border border-rule px-2 py-1.5 text-ink group-open:hidden">{t("展开表格", "show the table")}</span>
        <span className="label no-print hidden border border-rule px-2 py-1.5 text-ink group-open:inline">{t("收起表格", "hide the table")}</span>
      </summary>
      <div className="max-h-[520px] overflow-auto border-t border-rule px-4 pb-3">
        <DataTable table={table} />
      </div>
      <p className="border-t border-rule px-4 py-2.5 text-[12.5px] leading-relaxed text-ink-2">
        {t(
          "一次重复的加速比是把 ON 的第 i 次重复和 OFF 的第 i 次配对。建立 Context 和首次使用在计时段之前单独计时，不计入任何 ns/day：首次使用是第一步和第一次读能量，插件把推迟的设备初始化放在这里。“带降频标志的采样”是计时段内 nvidia-smi 采样里带这个标志的比例：它描述 GPU 在负载下的状态，不是数据质量标记。",
          'The speedup of a repeat pairs the i-th repeat of ON with the i-th of OFF. Context and first use are timed before the timed section and are not part of any ns/day: the first use is the first step and energy read-out, where the plugin does the device set-up it defers. "Samples with a throttle flag" is the share of the nvidia-smi samples inside the timed section that carry one: it describes the state of the GPU under load and is not a data-quality flag.',
        )}
      </p>
    </details>
  );
}

/** The flags and notes of the runs on show, one line per run: short chips, the full words in their titles and in the table view. */
function RunMarks({ systems, ensemble, planned }: { systems: MdSystem[]; ensemble: Ensemble; planned: number | null }) {
  const { t, lang } = useLang();
  const marked = systems
    .map((system) => ({ system, flags: runFlagItems(system.runs?.[ensemble], planned), notes: runNotes(system.runs?.[ensemble]) }))
    .filter((entry) => hasBothArms(entry.system.runs?.[ensemble]) && (entry.flags.length > 0 || entry.notes.length > 0));
  if (!marked.length) return null;
  // a column of its own for the flags that belong to neither arm, when a run carries one
  const anyRun = marked.some((entry) => entry.flags.some((flag) => flag.arm === "run"));
  const chips = (flags: RunFlag[]) =>
    flags.length ? (
      <span className="flex flex-wrap gap-1">
        {flags.map((flag, index) => (
          <span key={`${flag.code}-${index}`} className="chip chip-warn" title={flagText(flag, lang)}>
            {pick(flagShort(flag.code), lang)}
          </span>
        ))}
      </span>
    ) : (
      <span className="text-ink-3">–</span>
    );
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-collapse text-[12px]">
        <thead>
          <tr>
            <th className="label border-b border-rule py-1.5 pr-3 text-left font-normal">{t("带标记或备注的测量", "Runs with a flag or a note")}</th>
            {ARMS.map((arm) => (
              <th key={arm.key} className="label border-b border-rule px-3 py-1.5 text-left font-normal">
                <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px]" style={{ background: arm.color }} />
                {t(`${arm.label} 一侧的标记`, `flags on ${arm.label}`)}
              </th>
            ))}
            {anyRun && <th className="label border-b border-rule px-3 py-1.5 text-left font-normal">{t("整次测量的标记", "flags on the run as a whole")}</th>}
            <th className="label border-b border-rule px-3 py-1.5 text-left font-normal">{t("备注（不是标记）", "notes (not flags)")}</th>
          </tr>
        </thead>
        <tbody>
          {marked.map(({ system, flags, notes }) => (
            <tr key={systemName(system, lang)} className="border-b border-grid align-top">
              <td className="whitespace-nowrap py-1.5 pr-3 font-semibold text-ink">
                {systemName(system, lang)}
                {flags.length === 0 && <span className="ml-2 font-normal text-ink-3">{t("干净", "clean")}</span>}
              </td>
              <td className="px-3 py-1.5">{chips(flags.filter((flag) => flag.arm === "off"))}</td>
              <td className="px-3 py-1.5">{chips(flags.filter((flag) => flag.arm === "on"))}</td>
              {anyRun && <td className="px-3 py-1.5">{chips(flags.filter((flag) => flag.arm === "run"))}</td>}
              <td className="px-3 py-1.5 text-ink-2">
                {notes.length ? (
                  <span className="flex flex-wrap gap-1">
                    {notes.map((note) => (
                      <span key={note.code} className="chip" title={pick(note.text, lang)}>
                        {pick(flagShort(note.code), lang)}
                        {note.code === "clock_mismatch" && isNum(system.runs?.[ensemble]?.clock_ratio_on_over_off) ? ` ON÷OFF ${fixed(system.runs?.[ensemble]?.clock_ratio_on_over_off, 3)}` : ""}
                      </span>
                    ))}
                  </span>
                ) : (
                  <span className="text-ink-3">–</span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Throughput({ md, ensemble }: { md: MdBlock | null | undefined; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  const groups = groupedSystems(md);
  const systems = groups.flatMap((group) => group.systems);
  const settings = md?.settings ?? {};
  const planned = isNum(settings.repeats) ? settings.repeats : null;
  const flagsOf = (system: MdSystem) => runFlagItems(system.runs?.[ensemble], planned).map((flag) => flagText(flag, lang));
  const kinds = boundsKinds(md);
  const bounds = lang === "zh" ? (kinds.length === 1 ? (kinds[0] === "min-max" ? "最慢到最快" : "p05 到 p95") : "下界到上界") : kinds.length === 1 ? boundsWords(kinds[0], true) : "low to high";
  const boundsZh = kinds.length === 1 ? (kinds[0] === "min-max" ? "最慢到最快" : "p05 到 p95") : "下界到上界";
  const rows: ChartRow[] = groups.flatMap((group) =>
    group.systems.map((system): ChartRow => {
      const run = system.runs?.[ensemble];
      const base = { id: systemName(system, lang), label: systemName(system, lang), sub: isNum(system.n_atoms) ? `${int(system.n_atoms)} ${t("原子", "atoms")}` : undefined, group: groups.length > 1 ? pick(group.title, lang) : undefined };
      if (!hasBothArms(run)) return { ...base, points: [], message: missingReason(system, ensemble, lang === "zh") };
      const { off, on } = run;
      const [bOff, bOn] = [armBounds(off), armBounds(on)];
      const perRepeat = (arm: Arm) => finite(arm.ns_per_day_per_repeat).map((v) => nsPerDay(v)).join(" · ") || "n/a";
      const repeats = isNum(run.speedup_per_repeat_min) && isNum(run.speedup_per_repeat_max) ? ([run.speedup_per_repeat_min, run.speedup_per_repeat_max] as [number, number]) : minMax(run.speedup_per_repeat ?? []);
      const notes = runNotes(run).map((note) => pick(note.text, lang));
      return {
        ...base,
        connect: true,
        points: [
          { key: "off", value: off.ns_per_day, color: COLOR.off },
          { key: "on", value: on.ns_per_day, color: COLOR.on },
        ],
        spread: [spreadLane("off", COLOR.off, off), spreadLane("on", COLOR.on, on)],
        result: times(run.speedup),
        resultSub: repeats ? rangeText(repeats) : undefined,
        flags: flagsOf(system),
        notes,
        tip: (
          <>
            <TipTitle>
              {systemName(system, lang)} · {int(system.n_atoms)} {t("原子", "atoms")} · {ensemble.toUpperCase()}
            </TipTitle>
            <TipGrid
              head={ARMS.map((a) => ({ label: a.label, color: a.color }))}
              rows={[
                [t("ns/day，所有计时块的中位数", "ns/day, median of the pooled blocks"), nsPerDay(off.ns_per_day), nsPerDay(on.ns_per_day)],
                [`ns/day, ${bounds}`, `${nsPerDay(bOff.low)}–${nsPerDay(bOff.high)}`, `${nsPerDay(bOn.low)}–${nsPerDay(bOn.high)}`],
                [t("每次重复的 ns/day", "ns/day of each repeat"), perRepeat(off), perRepeat(on)],
                ["ms/step", fixed(off.ms_per_step, 3), fixed(on.ms_per_step, 3)],
                [t("计时块数（合并）", "timed blocks, pooled"), int(blockCount(off)), int(blockCount(on))],
                [t("每块步数", "steps per block"), stepsText(off), stepsText(on)],
                [t("重复次数（其中 GPU 被占用）", "repeats (with the GPU shared)"), `${int(off.n_repeats)} (${int(off.disturbed_repeats)})`, `${int(on.n_repeats)} (${int(on.disturbed_repeats)})`],
                [t("建立 Context，s（不计时）", "building the Context, s (untimed)"), fixed(contextSeconds(off), 2), fixed(contextSeconds(on), 2)],
                [t("首次使用，s（不计时）", "first use, s (untimed)"), fixed(off.first_use_seconds, 2), fixed(on.first_use_seconds, 2)],
                [t("稳定 · 能量有限", "stable · finite energy"), `${yesNo(off.stable)} · ${yesNo(off.finite)}`, `${yesNo(on.stable)} · ${yesNo(on.finite)}`],
              ]}
            />
            <div className="mt-1.5 border-t pt-1.5 text-[11px]" style={{ borderColor: "color-mix(in srgb, var(--tip-ink) 25%, transparent)", color: "var(--tip-ink-2)" }}>
              <div>OFF: {off.notes?.integrator ?? "n/a"}</div>
              <div>ON: {on.notes?.integrator ?? "n/a"}</div>
              {on.plugin_convolution && (
                <div>
                  ON {t("卷积", "convolution")}: {convolutionText(on.plugin_convolution, lang === "zh")}
                </div>
              )}
            </div>
            <TipRow color={COLOR.ink} value={times(run.speedup)} label={t(`加速比（包络 ${fixed(run.speedup_low, 2)} 到 ${fixed(run.speedup_high, 2)}）`, `speedup (envelope ${fixed(run.speedup_low, 2)} to ${fixed(run.speedup_high, 2)})`)} />
            {repeats && <TipRow value={`${rangeText(repeats)}×`} label={t("单次重复的 ON ÷ OFF", "single repeats, ON ÷ OFF")} />}
            <TipFlags flags={flagsOf(system)} />
            {notes.map((note) => (
              <div key={note} className="mt-1 max-w-[360px]" style={{ color: "var(--tip-ink-2)" }}>
                {t("备注：", "Note: ")}
                {note}
              </div>
            ))}
          </>
        ),
      };
    }),
  );
  const measured = rows.filter((r) => !r.message);
  const flagged = systems.filter((s) => hasBothArms(s.runs?.[ensemble]) && flagsOf(s).length > 0);
  const noted = systems.filter((s) => runNotes(s.runs?.[ensemble]).length > 0);
  const arms = systems.flatMap((s) => [s.runs?.[ensemble]?.off, s.runs?.[ensemble]?.on]).filter((arm) => arm !== undefined);
  const allSteps = arms.flatMap(blockSteps);
  const blockFlags = mdBlockFlags(md);
  const blocksPerRepeat = isNum(settings.n_blocks) ? settings.n_blocks : isNum(settings.min_blocks) ? settings.min_blocks : null;
  const fixedBlocks = isNum(settings.n_blocks) || (isNum(settings.min_blocks) && settings.min_blocks === settings.max_blocks);

  const pair = (a: string, b: string) => `${a} / ${b}`;
  const groupWord = (id: string) => (id === "benchmark" ? t("基准集", "benchmark set") : id === "reference" ? t("参考", "reference") : "");
  const table: TableSpec = {
    head: [
      t("体系", "System"),
      t("组", "Group"),
      t("原子数", "Atoms"),
      "OFF ns/day",
      `OFF ${bounds}`,
      "ON ns/day",
      `ON ${bounds}`,
      t("加速比 (×)", "Speedup (×)"),
      t("单次重复，最小–最大 (×)", "Single repeats, min–max (×)"),
      t("包络 (×)", "Envelope (×)"),
      "OFF ms/step",
      "ON ms/step",
      "Context OFF / ON, s",
      t("首次使用 OFF / ON，s", "First use OFF / ON, s"),
      t("每块步数 OFF / ON", "Steps per block OFF / ON"),
      t("合并的块数 OFF / ON", "Pooled blocks OFF / ON"),
      t("重复次数 OFF / ON", "Repeats OFF / ON"),
      t("GPU 被占用的重复 OFF / ON", "Repeats with the GPU shared OFF / ON"),
      t("GPU 频率 ON ÷ OFF", "GPU clock ON ÷ OFF"),
      t("ON 的积分器", "ON integrator"),
      t("数据质量标记", "Data-quality flags"),
      t("备注", "Notes"),
    ],
    rows: groups.flatMap((group) =>
      group.systems.map((system) => {
        const run = system.runs?.[ensemble];
        if (!hasBothArms(run)) return [systemName(system, lang), groupWord(group.id), int(system.n_atoms), missingReason(system, ensemble, lang === "zh") ?? "n/a", ...Array<string>(18).fill("")];
        const { off, on } = run;
        const [bOff, bOn] = [armBounds(off), armBounds(on)];
        return [
          systemName(system, lang),
          groupWord(group.id),
          int(system.n_atoms),
          nsPerDay(off.ns_per_day),
          `${nsPerDay(bOff.low)}–${nsPerDay(bOff.high)}`,
          nsPerDay(on.ns_per_day),
          `${nsPerDay(bOn.low)}–${nsPerDay(bOn.high)}`,
          fixed(run.speedup, 2),
          isNum(run.speedup_per_repeat_min) && isNum(run.speedup_per_repeat_max) ? `${fixed(run.speedup_per_repeat_min, 2)}–${fixed(run.speedup_per_repeat_max, 2)}` : "n/a",
          `${fixed(run.speedup_low, 2)}–${fixed(run.speedup_high, 2)}`,
          fixed(off.ms_per_step, 3),
          fixed(on.ms_per_step, 3),
          pair(fixed(contextSeconds(off), 2), fixed(contextSeconds(on), 2)),
          pair(fixed(off.first_use_seconds, 2), fixed(on.first_use_seconds, 2)),
          pair(stepsText(off), stepsText(on)),
          pair(int(blockCount(off)), int(blockCount(on))),
          pair(int(off.n_repeats), int(on.n_repeats)),
          pair(int(off.disturbed_repeats), int(on.disturbed_repeats)),
          fixed(run.clock_ratio_on_over_off, 3),
          on.notes?.integrator ?? "n/a",
          flagsOf(system).join("; ") || t("无", "none"),
          runNotes(run)
            .map((note) => pick(note.text, lang))
            .join("; ") || t("无", "none"),
        ];
      }),
    ),
  };

  return (
    <Section
      id="throughput"
      no="02"
      title={t("MD 吞吐量", "MD throughput")}
      lead={t(
        "横轴是对数轴，相等的距离就是相等的倍数：每条连线的长度就是加速比，与体系大小无关。计时块的波动在右边单独画，用百分比刻度：每个计时块一个点，相对于该路径的中位数。",
        "The axis is logarithmic, so equal distances are equal ratios: the length of each connector is the speedup, whatever the size of the system. The spread of the timed blocks has a panel of its own on the right, on a percent scale: every timed block as a dot, relative to the median of its arm.",
      )}
    >
      {blockFlags.length > 0 && (
        <div className="panel px-4 pb-1 pt-3">
          <FlagTag severity={blockFlags.some((f) => f.severity === "crit") ? "crit" : "warn"}>
            {blockFlags.some((f) => f.severity === "crit") ? t("demo2 的结果文件不是一次完整的测量", "the demo2 result file is not a finished measurement") : t("关于整个 demo2 运行的说明", "a note on the whole demo2 run")}
          </FlagTag>
          <FlagList flags={blockFlags} link={false} className="mt-1" />
        </div>
      )}
      {measured.length === 0 ? (
        <Empty what={md ? t(`没有体系在 ${ensemble.toUpperCase()} 下测量。`, `No system was measured under ${ensemble.toUpperCase()}.`) : t("结果目录里没有 demo2 的结果。", "No demo2 result in the results directory.")} command="bash in_env.sh python demo2_md_on_off.py" />
      ) : (
        <>
          <Figure
            title={t(`各体系的吞吐量，${ensemble.toUpperCase()}`, `Throughput by system, ${ensemble.toUpperCase()}`)}
            subtitle={t(
              "原版 OpenMM（OFF）与 cuPotential（ON）的 ns/day：所有重复的计时块合并后的中位数；右端是加速比，其下是单次重复的最小到最大",
              "ns/day of stock OpenMM (OFF) and cuPotential (ON): median over the pooled timed blocks of all repeats; at the right the speedup, under it the smallest to largest single repeat",
            )}
            legend={[
              { label: t("OFF，原版 OpenMM", "OFF, stock OpenMM"), color: COLOR.off, shape: "dot" },
              { label: t("ON，cuPotential", "ON, cuPotential"), color: COLOR.on, shape: "dot" },
              { label: t(`计时块的${boundsZh}（${kinds[0] ?? "bounds"}）`, `${bounds} of the timed blocks (${kinds[0] ?? "bounds"})`), color: COLOR.muted, shape: "band" },
              ...(flagged.length ? [{ label: t("带数据质量标记的测量", "run with a data-quality flag"), color: COLOR.ink, shape: "warn" as const }] : []),
              ...(noted.length ? [{ label: t("带备注的测量（ⓘ，不是缺陷）", "run with a note (ⓘ, not a defect)"), color: COLOR.muted, shape: "ring" as const }] : []),
            ]}
            table={table}
            noteZh={
              <span className="flex flex-col gap-2.5">
                <span>
                  每次重复：首次使用和预热（{int(settings.warmup_steps as number)} 步）、一个不计时的校准块，然后是{blocksPerRepeat !== null ? ` ${fixedBlocks ? "" : "至少 "}${int(blocksPerRepeat)} 个` : ""}计时块，每块至少 {int(settings.block_steps as number)} 步
                  {isNum(settings.min_block_seconds) && settings.min_block_seconds > 0 ? `、至少 ${settings.min_block_seconds} s` : ""}
                  {allSteps.length ? `（这里每块 ${int(Math.min(...allSteps))} 到 ${int(Math.max(...allSteps))} 步）` : ""}，每块结束时先读一次能量再读时钟
                  {isNum(settings.repeats) ? `；每条路径 ${settings.repeats} 次重复，顺序 ${String(settings.order ?? "n/a")}` : ""}。建立 Context 和首次使用单独计时，在每行的提示和表格视图里，不计入任何 ns/day。
                </span>
                {flagged.length === 0 && noted.length === 0 ? <Status kind="good">{`${ensemble.toUpperCase()} 下没有数据质量标记：demo2 把每次测量都标为干净`}</Status> : <RunMarks systems={systems} ensemble={ensemble} planned={planned} />}
              </span>
            }
            note={
              <span className="flex flex-col gap-2.5">
                <span>
                  Per repeat: first use and warm-up ({int(settings.warmup_steps as number)} steps), one untimed calibration block, then{" "}
                  {blocksPerRepeat !== null ? `${fixedBlocks ? "" : "at least "}${int(blocksPerRepeat)} timed blocks` : "the timed blocks"} of at least {int(settings.block_steps as number)} steps
                  {isNum(settings.min_block_seconds) && settings.min_block_seconds > 0 ? ` and at least ${settings.min_block_seconds} s` : ""}
                  {allSteps.length ? ` (${int(Math.min(...allSteps))} to ${int(Math.max(...allSteps))} steps per block here)` : ""}, each closed by an energy read-out before the clock is read
                  {isNum(settings.repeats) ? `; ${settings.repeats} repeats per arm in the order ${String(settings.order ?? "n/a")}` : ""}. Building the Context and the first use are timed separately and are
                  in the row tooltip and the table view, never in a ns/day.
                </span>
                {flagged.length === 0 && noted.length === 0 ? (
                  <Status kind="good">{t(`${ensemble.toUpperCase()} 下没有数据质量标记：demo2 把每次测量都标为干净`, `no data-quality flag under ${ensemble.toUpperCase()}: demo2 marked every run as clean`)}</Status>
                ) : (
                  <RunMarks systems={systems} ensemble={ensemble} planned={planned} />
                )}
              </span>
            }
          >
            {(width) => (
              <RowChart
                width={width}
                rows={rows}
                xTitle={t("ns/day，对数轴", "ns/day, log scale")}
                format={(v) => (v >= 10 ? int(v) : fixed(v, 1))}
                spreadTitle={t("各计时块相对中位数，%", "timed blocks, % from median")}
                resultTitle={t("加速比 · 单次重复", "speedup · single repeats")}
                rowHeight={rows.length > 9 ? 40 : 46}
              />
            )}
          </Figure>
          {md && <RepeatsTable md={md} ensemble={ensemble} />}
        </>
      )}
    </Section>
  );
}

/** Speedup against atom count, beside the published range: the figure of section 03 and of the story. */
export function ScalingFigure({ md, ensemble, height = 320, fill = false }: { md: MdBlock | null | undefined; ensemble: Ensemble; height?: number; fill?: boolean }) {
  const { t, lang } = useLang();
  const points = speedupPoints(md).filter((p) => isNum(p.atoms));
  const own = points.filter((p) => p.ensemble === ensemble);
  const grouped = own.some((p) => p.group === "benchmark");
  const flagsOf = (p: (typeof points)[number]) => p.flagItems.map((flag) => flagText(flag, lang));
  const seriesOf = (key: string, label: string, list: typeof points, options: Partial<LineSeries>): LineSeries => ({
    key,
    label,
    color: COLOR.ink,
    x: list.map((p) => p.atoms),
    y: list.map((p) => p.speedup),
    lo: list.map((p) => p.low),
    hi: list.map((p) => p.high),
    marker: "dot",
    whiskers: true,
    warn: list.map((p) => (p.flagItems.length ? flagsOf(p).join("; ") : null)),
    hollow: list.map((p) => p.flagItems.length > 0),
    ...options,
  });
  const series: LineSeries[] = [];
  if (grouped) {
    series.push(seriesOf("benchmark", t("基准集蛋白", "benchmark proteins"), own.filter((p) => p.group === "benchmark"), {}));
    const reference = own.filter((p) => p.group !== "benchmark");
    if (reference.length) series.push(seriesOf("reference", t("参考体系", "reference systems"), reference, { color: COLOR.muted, dim: true, noLine: true }));
  } else if (own.length) series.push(seriesOf(ensemble, ensemble.toUpperCase(), own, {}));
  // a second ensemble, when the file has one, is drawn as context
  const other = points.filter((p) => p.ensemble !== ensemble);
  if (other.length) series.push(seriesOf("other", `${other[0].ensemble.toUpperCase()} ${t("（背景）", "(context)")}`, other, { color: COLOR.muted, dim: true, marker: "ring" }));
  if (series.length === 0) return <Empty what={t("还没有可画的加速比。", "No speedup to plot yet.")} command="bash in_env.sh python demo2_md_on_off.py" />;
  const flagged = own.filter((p) => p.flagItems.length > 0);
  const kinds = boundsKinds(md);
  // The axis follows the speedups themselves and the published box. An envelope far above them
  // is cut at the top edge instead of pressing every point against the bottom of the chart; the
  // tooltip and the table view give it in full.
  const yTop = Math.max(4.5, Math.ceil(Math.max(PUBLISHED.high, ...points.map((p) => p.speedup * 1.2)) * 2) / 2);
  // from half a unit under the lowest envelope and the published box: parity (1x) is on the axis only when a run is near it
  const yBottom = Math.max(0, Math.floor(Math.min(PUBLISHED.low, ...points.map((p) => p.low ?? p.speedup)) * 2) / 2 - 0.5);
  const cut = points.filter((p) => isNum(p.high) && p.high > yTop).length;
  // ticks at 1, 2, 3 and 5 times each power of ten: the smallest system then has a tick on either side
  const atomTicks = [1e3, 2e3, 3e3, 5e3, 1e4, 2e4, 3e4, 5e4, 1e5, 2e5, 3e5, 5e5, 1e6];
  const table: TableSpec = {
    head: [t("体系", "System"), t("组", "Group"), t("原子数", "Atoms"), t("系综", "Ensemble"), t("加速比 (×)", "Speedup (×)"), t("包络 (×)", "Envelope (×)"), t("数据质量标记", "Data-quality flags")],
    rows: points.map((p) => [
      pick(p.name, lang),
      p.group === "benchmark" ? t("基准集", "benchmark set") : p.group === "reference" ? t("参考", "reference") : "",
      int(p.atoms),
      p.ensemble.toUpperCase(),
      fixed(p.speedup, 2),
      isNum(p.low) && isNum(p.high) ? `${fixed(p.low, 2)}–${fixed(p.high, 2)}` : "n/a",
      fill ? (p.flagItems.length ? t("带标记", "flagged") : t("无", "none")) : flagsOf(p).join("; ") || t("无", "none"),
    ]),
  };
  return (
    <Figure
      title={t("加速比随原子数的变化", "Speedup against atom count")}
      subtitle={t(`ON ÷ OFF 及其包络，${ensemble.toUpperCase()}；灰框是 NVIDIA 公布的范围，仅作背景`, `ON ÷ OFF with its envelope, ${ensemble.toUpperCase()}; the grey box is NVIDIA's published range, as context`)}
      legend={[
        ...series.map((s) => ({ label: s.label, color: s.color, shape: s.dim ? ("ring" as const) : ("dot" as const) })),
        { label: t("包络", "envelope"), color: COLOR.ink, shape: "band" as const },
        { label: t("NVIDIA 公布：另外七款 GPU（NPT）", "published: seven other GPUs (NPT)"), color: COLOR.muted, shape: "band" as const },
        ...(flagged.length ? [{ label: t("带标记的测量（空心）", "flagged run (hollow mark)"), color: COLOR.ink, shape: "warn" as const }] : []),
      ]}
      table={table}
      fill={fill}
      noteZh={fill ? undefined : `灰框不是目标：NVIDIA 公布的图覆盖 ${int(PUBLISHED.atomsLow)} 到 ${int(PUBLISHED.atomsHigh)} 原子的六个体系、另外七款 GPU（NPT、混合精度），每款 GPU 上最大的加速比在 ${times(PUBLISHED.low)} 到 ${times(PUBLISHED.high)} 之间；这里测的 GPU 不在其中。包络：下界 = ON 的下界 ÷ OFF 的上界，上界 = ON 的上界 ÷ OFF 的下界（上下界是${kinds.length === 1 ? (kinds[0] === "min-max" ? "最慢和最快的计时块" : "计时块的 p05 和 p95") : "各路径记录的界"}），不是置信区间。连线只是引导视线，不是模型。${cut > 0 ? `有 ${cut} 个点的包络超出了纵轴，在上边缘截断；提示和表格视图里有完整的数。` : ""}${flagged.length > 0 ? `${own.length} 个点里有 ${flagged.length} 个来自带标记的测量（第 02 节列出标记）。` : ""}`}
      note={
        fill ? undefined : (
          <span className="flex flex-col items-start gap-1.5">
            <span>
              The grey box is context, not a target: NVIDIA's published chart covers six systems of {int(PUBLISHED.atomsLow)} to {int(PUBLISHED.atomsHigh)} atoms on seven other GPUs (NPT, mixed precision),
              where the largest speedup per GPU lies between {times(PUBLISHED.low)} and {times(PUBLISHED.high)}. The GPU measured here is not among them. Envelope: low = ON low ÷ OFF high, high = ON high ÷
              OFF low, where low and high are the {kinds.length === 1 ? boundsWords(kinds[0]) : "bounds each arm records"} of an arm's pooled blocks; it is not a confidence interval. Lines join the
              systems in order of size as a guide for the eye, not a model.
              {cut > 0 && ` The envelope of ${cut} ${cut === 1 ? "point reaches" : "points reach"} beyond the axis and is cut at the top edge; the tooltip and the table view give it in full.`}
            </span>
            {flagged.length > 0 && <FlagTag>{t(`${own.length} 个点里有 ${flagged.length} 个来自带标记的测量（第 02 节列出标记）`, `${flagged.length} of ${own.length} points come from a flagged run (section 02 names the flags)`)}</FlagTag>}
          </span>
        )
      }
    >
      {(width, room) => (
        <LineChart
          width={width}
          height={room > 0 ? room : height}
          series={series}
          xScale="log"
          xDomain={[Math.min(...points.map((p) => p.atoms as number), PUBLISHED.atomsLow), Math.max(...points.map((p) => p.atoms as number), PUBLISHED.atomsHigh)]}
          yDomain={[yBottom, yTop]}
          clampY
          xTicks={width < 560 ? atomTicks.filter((tick) => /^[13]/.test(String(tick))) : atomTicks}
          xTitle={t("原子数，对数轴", "atoms, log scale")}
          yTitle={t("加速比，ON ÷ OFF", "speedup, ON ÷ OFF")}
          xFormat={compactAtoms}
          yFormat={(v) => `${v}×`}
          refLines={yBottom <= 1 ? [{ y: 1, label: t("1× 持平", "1× parity") }] : []}
          boxes={[
            {
              x0: PUBLISHED.atomsLow,
              x1: PUBLISHED.atomsHigh,
              y0: PUBLISHED.low,
              y1: PUBLISHED.high,
              label: t("NVIDIA 公布：每款 GPU 上最大的加速比，另外七款 GPU，NPT", "published: largest speedup per GPU, seven other GPUs, NPT"),
              shortLabel: t("NVIDIA 公布，其他 GPU", "published, other GPUs"),
            },
          ]}
          ariaLabel={t("cuPotential ON 相对 OFF 的加速比随原子数的变化", "Speedup of cuPotential ON over OFF against the number of atoms")}
          renderTip={(x) => {
            const here = points.filter((p) => p.atoms === x);
            return (
              <>
                <TipTitle>
                  {here[0] ? pick(here[0].name, lang) : ""} · {int(x)} {t("原子", "atoms")}
                </TipTitle>
                {here.map((p) => (
                  <TipRow key={p.ensemble} color={p.group === "reference" || p.ensemble !== ensemble ? COLOR.muted : COLOR.ink} value={times(p.speedup)} label={`${p.ensemble.toUpperCase()} (${t("包络", "envelope")} ${fixed(p.low, 2)}–${fixed(p.high, 2)})`} />
                ))}
                <TipFlags flags={here.flatMap((p) => flagsOf(p))} />
              </>
            );
          }}
        />
      )}
    </Figure>
  );
}

/** The systems that have a run with both arms under an ensemble, in group order: what a system selector offers. */
export function measuredSystems(md: MdBlock | null | undefined, ensemble: Ensemble): MdSystem[] {
  const grouped = groupedSystems(md).flatMap((group) => group.systems);
  return (grouped.length ? grouped : sortedSystems(md)).filter((system) => hasBothArms(system.runs?.[ensemble]));
}
