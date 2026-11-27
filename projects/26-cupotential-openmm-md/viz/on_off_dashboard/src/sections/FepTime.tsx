/**
 * 08 Time to solution of the FEP edge.
 *
 * First what was MEASURED: the wall time of every leg per arm, as the run was made, taken apart
 * into what an arm pays once per Context (building it, the first use, to which the plugin defers
 * its device set-up (upstream/plugins/openmm/tests/test_compact_policy.py), the first energy
 * sweep), what every window pays on top (state switch, warm-ups), the dynamics, and the
 * re-evaluation of every sample at all lambda states.
 *
 * Then the explorer: a linear model of the same numbers, wall time = one-off x k + n x (overhead
 * + cost per ps x window length), with the window length AND the way Contexts are used (one per
 * arm and leg, or one per window) as controls, for one leg or for the whole edge. The measured
 * run is marked; everything else is a linear extrapolation and is labelled as one.
 */
import { useState } from "react";

import { DataTable, Figure } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { StackBar } from "@/components/chart/StackBar";
import { Solution } from "@/demo/Solution";
import { pick, useLang } from "@/i18n";
import { ARMS } from "@/lib/derive";
import type { Leg } from "@/lib/derive";
import { combineModels, contextWords, isMeasuredPoint, legSeconds, partsOf } from "@/lib/fepTime";
import type { ContextMode, SetupPart, TimeModel } from "@/lib/fepTime";
import { duration, fixed, int, isNum, simLength, times } from "@/lib/format";
import { fepUnfinished } from "@/lib/quality";
import type { Dashboard } from "@/lib/types";
import { ratioWords, timeVerdict } from "@/lib/verdict";
import { Empty, FindingLine, FlagTag, LegSwitch, Section } from "./kit";

/** Shades of what an arm pays before it samples: the parts of the one-off cost from dark to light, then the per-window overhead. */
const SHADE: Record<string, number> = { context_s: 86, first_use_s: 66, first_sweep_s: 48, one_off_s: 70, overhead: 26 };
const grey = (share: number) => `color-mix(in srgb, var(--ink) ${share}%, var(--surface))`;

const PART_WORDS: Record<string, [string, string]> = {
  context_s: ["建立 Context", "building the Context"],
  first_use_s: ["首次使用（插件推迟到这里的设备初始化）", "first use (the plugin's deferred device set-up)"],
  first_sweep_s: ["第一次能量扫描", "first energy sweep"],
  one_off_s: ["Context 的一次性开销", "one-off cost of the Context"],
};

/** The one-off cost of an arm as it was paid, in its parts: the model's parts scaled to the measured total. */
function oneOffParts(model: TimeModel, key: "off" | "on"): SetupPart[] {
  const parts = model[key].oneOffParts;
  const sum = parts.reduce((total, part) => total + part.seconds, 0);
  const paid = model[key].totals.oneOff;
  return sum > 0 ? parts.map((part) => ({ ...part, seconds: (part.seconds / sum) * paid })) : [{ key: "one_off_s", label: "one-off", long: "one-off", seconds: paid }];
}

/** Where the wall time of every leg went, per arm: the measured totals, taken apart. */
function TimeSplit({ entries }: { entries: { leg: Leg; model: TimeModel }[] }) {
  const { t, lang } = useLang();
  const word = (key: string) => PART_WORDS[key]?.[lang === "zh" ? 0 : 1] ?? key;
  const several = entries.length > 1;
  const rows = entries.flatMap(({ leg, model }) =>
    ARMS.map((arm) => {
      const totals = model[arm.key].totals;
      return {
        key: `${leg.id}-${arm.key}`,
        label: several ? `${lang === "zh" ? leg.labelBi.zh : leg.id} ${arm.label}` : arm.label,
        parts: [
          ...oneOffParts(model, arm.key).map((part) => ({ key: part.key, label: word(part.key), value: part.seconds, color: grey(SHADE[part.key] ?? 70), ink: (SHADE[part.key] ?? 70) > 55 ? "var(--surface)" : "var(--ink)" })),
          { key: "overhead", label: t("每个窗口的额外开销", "per-window overhead"), value: totals.overhead, color: grey(SHADE.overhead), ink: "var(--ink)" },
          { key: "dynamics", label: t("动力学", "dynamics"), value: totals.dynamics, color: arm.color, ink: "var(--fill-ink)" },
          { key: "energy", label: t("能量重算", "energy re-evaluation"), value: totals.energy, color: arm.soft, ink: "var(--soft-ink)" },
        ],
      };
    }),
  );
  const partKeys = Array.from(new Set(entries.flatMap(({ model }) => ARMS.flatMap((arm) => oneOffParts(model, arm.key).map((part) => part.key)))));
  // the table: one block per leg, the two arms side by side with the quotient of the two, then the edge
  const lines = (model: TimeModel): { label: string; off: number; on: number; kind: "part" | "sum" | "all" }[] => {
    const part = (key: "off" | "on", name: string) => oneOffParts(model, key).find((p) => p.key === name)?.seconds ?? NaN;
    return [
      ...partKeys.map((name) => ({ label: word(name), off: part("off", name), on: part("on", name), kind: "part" as const })),
      { label: model.mode === "shared" ? t("第一次采样之前，一次性付出", "before the first sample, paid once") : t(`第一次采样之前 × ${int(model.n)} 个 Context`, `before the first sample × ${int(model.n)} Contexts`), off: model.off.totals.oneOff, on: model.on.totals.oneOff, kind: "sum" },
      ...overheadKeys(model).map((name) => ({ label: overheadWord(name), off: overheadPart(model, "off", name), on: overheadPart(model, "on", name), kind: "part" as const })),
      { label: t(`每个窗口的额外开销 × ${int(model.n)}（以上各项之和）`, `per-window overhead × ${int(model.n)} (the sum of the parts above)`), off: model.off.totals.overhead, on: model.on.totals.overhead, kind: "sum" },
      { label: t("动力学", "dynamics"), off: model.off.totals.dynamics, on: model.on.totals.dynamics, kind: "sum" },
      { label: t("能量重算（每个样本在所有 λ 态上）", "energy re-evaluation (every sample at all lambda states)"), off: model.off.totals.energy, on: model.on.totals.energy, kind: "sum" },
      { label: t("这一支合计", "the leg in all"), off: model.off.totals.all, on: model.on.totals.all, kind: "all" },
    ];
  };
  // what every window pays on top, as totals over the windows used, scaled to the measured overhead of the leg
  const overheadKeys = (model: TimeModel) => Array.from(new Set([...model.on.overheadSums, ...model.off.overheadSums].map((part) => part.key)));
  const overheadPart = (model: TimeModel, key: "off" | "on", name: string) => partsOf(model[key].overheadSums, model[key].totals.overhead).find((part) => part.key === name)?.seconds ?? 0;
  const overheadWord = (name: string) =>
    name === "thermal_warmup_s"
      ? t("基准测试自带的热预热（生产运行不付）", "the benchmark's thermal warm-up (a production run does not pay it)")
      : name === "state_switch_s"
        ? t("把 Context 切换到窗口的状态", "moving the Context to the window")
        : name === "warmup_s"
          ? t("预热步", "warm-up steps")
          : name === "first_sweep_s"
            ? t("每个窗口一次不计时的能量扫描", "one untimed energy sweep per window")
            : word(name);
  const ratio = (off: number, on: number) => (on > 0 && Number.isFinite(off) ? times(off / on, off / on < 0.1 ? 3 : 2) : "n/a");
  const edge = { off: entries.reduce((sum, e) => sum + e.model.off.totals.all, 0), on: entries.reduce((sum, e) => sum + e.model.on.totals.all, 0) };
  const table: TableSpec = {
    head: [t("哪一支", "Leg"), t("部分", "Part"), "OFF", "ON", "OFF ÷ ON"],
    rows: [
      ...entries.flatMap(({ leg, model }) => lines(model).map((line) => [leg.id, line.label, duration(line.off), duration(line.on), line.kind === "part" ? "" : ratio(line.off, line.on)])),
      ...(several ? [[t("整条边", "edge"), t("各支合计", "all legs"), duration(edge.off), duration(edge.on), ratio(edge.off, edge.on)]] : []),
    ],
  };
  const first = entries[0].model;
  const tainted = entries.reduce((sum, e) => sum + e.model.tainted, 0);
  return (
    <Figure
      title={t("实测：每一支的墙钟时间花在了哪里", "Measured: where the wall time of each leg went")}
      subtitle={t(
        `按实际运行的方式（${contextWords(first, first.mode, "zh")}），比较所用到的窗口的墙钟时间之和，每窗口 ${simLength(first.productionPs)}：采样之前付出的（灰）、动力学和能量重算（彩色）`,
        `wall time of the windows the comparison uses, ${simLength(first.productionPs)} each, as the run was made (${contextWords(first)}): what is paid before sampling (greys), then the dynamics and the energy re-evaluation (colour)`,
      )}
      legend={[
        ...partKeys.map((key) => ({ label: word(key), color: grey(SHADE[key] ?? 70), shape: "rect" as const })),
        { label: t("每个窗口的额外开销", "per-window overhead"), color: grey(SHADE.overhead), shape: "rect" as const },
        ...ARMS.flatMap((arm) => [
          { label: `${arm.label} ${t("动力学", "dynamics")}`, color: arm.color, shape: "rect" as const },
          { label: `${arm.label} ${t("能量重算", "energy re-evaluation")}`, color: arm.soft, shape: "rect" as const },
        ]),
      ]}
      table={table}
      noteZh={`每个比值都是同一行里 OFF ÷ ON：大于 1 表示 ON 在这一部分用时更少。插件把设备初始化推迟到 Context 的第一次使用（upstream/plugins/openmm/tests/test_compact_policy.py）；${first.mode === "shared" ? "每条路径每支共用一个 Context，这笔开销只付一次。" : "每个窗口一个 Context，每个窗口都要付这笔开销。"}`}
      note={
        <span className="flex flex-col items-start gap-1.5">
          <span>
            Each ratio is OFF ÷ ON of the two numbers in its row: above 1, ON needed less time for that part. The numbers are sums over the window pairs the comparison uses
            {first.totalsFrom === "time_to_solution" ? "; the total of each arm is the one demo3 recorded (time_to_solution.measured)" : ""}. The plugin defers its device set-up to the first use of a Context
            (upstream/plugins/openmm/tests/test_compact_policy.py); {first.mode === "shared" ? "with one Context per arm and leg that is paid once per leg" : "with one Context per window every window pays it"}.
            {first.includes ? ` Included: ${first.includes}.` : ""}
            {first.excludes ? ` Left out: ${first.excludes}.` : ""}
          </span>
          {tainted > 0 && <FlagTag>{t(`用到的窗口里有 ${tainted} 对采样时 GPU 被别的任务占用：这些计时不干净`, `${tainted} of the window pairs used were sampled while another job used the GPU: these timings are not clean`)}</FlagTag>}
        </span>
      }
    >
      {(width) => (
        <div className="space-y-4">
          <StackBar
            width={width}
            xTitle={t("所用窗口的墙钟时间，s", "wall time of the windows used, s")}
            unit="s"
            format={(v) => fixed(v, v > 0 && v < 10 ? 1 : 0)}
            whole={(row) => t(`占 ${row.label} 合计的比例`, `of the ${row.label} total`)}
            rows={rows}
            labelWidth={several ? (lang === "zh" ? 104 : 96) : 44}
            inside={false}
          />
          {/* the same split as numbers: per leg, the two arms side by side, and the quotient of the two */}
          <div className={several && width >= 900 ? "grid grid-cols-2 gap-x-8" : "space-y-4"}>
            {entries.map(({ leg, model }) => (
              <table key={leg.id} className="w-full border-collapse self-start text-[12.5px]">
                <thead>
                  <tr>
                    <th className="label border-b border-rule py-1.5 text-left font-normal">
                      {several ? pick(leg.labelBi, lang) : t("这一支", "The leg")} · {t(`${int(model.n)} 个窗口之和`, `sum over ${int(model.n)} windows`)}
                    </th>
                    {ARMS.map((arm) => (
                      <th key={arm.key} className="label border-b border-rule py-1.5 pl-3 text-right font-normal">
                        <span className="mr-1.5 inline-block h-2 w-2 rounded-[1px]" style={{ background: arm.color }} />
                        {arm.label}
                      </th>
                    ))}
                    <th className="label whitespace-nowrap border-b border-rule py-1.5 pl-3 text-right font-normal">OFF ÷ ON</th>
                  </tr>
                </thead>
                <tbody>
                  {lines(model).map((line) => (
                    <tr key={line.label} className={`border-b ${line.kind === "all" ? "border-rule font-semibold" : "border-grid"}`} data-ratio-row={line.kind === "part" ? undefined : "time-split"}>
                      <td className={`py-1 pr-2 ${line.kind === "part" ? "pl-4 text-ink-3" : "text-ink-2"}`}>{line.label}</td>
                      <td className="num whitespace-nowrap py-1 pl-3 text-right text-ink" data-ratio="off">
                        {duration(line.off)}
                      </td>
                      <td className="num whitespace-nowrap py-1 pl-3 text-right text-ink" data-ratio="on">
                        {duration(line.on)}
                      </td>
                      <td className="num whitespace-nowrap py-1 pl-3 text-right text-ink" data-ratio="value">
                        {line.kind === "part" ? "" : ratio(line.off, line.on)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            ))}
          </div>
          {several && (
            <div className="flex flex-wrap items-baseline gap-x-5 gap-y-1 border-t border-rule pt-3 text-[13px]" data-ratio-row="time-edge">
              <span className="label">{t("整条边（各支合计），实测", "the edge (all legs), measured")}</span>
              <span className="num font-semibold text-ink">
                OFF <span data-ratio="off">{duration(edge.off)}</span>
              </span>
              <span className="num font-semibold text-ink">
                ON <span data-ratio="on">{duration(edge.on)}</span>
              </span>
              <span className="text-ink-2">
                OFF ÷ ON{" "}
                <span className="num font-semibold text-ink" data-ratio="value">
                  {ratio(edge.off, edge.on)}
                </span>{" "}
                · {ratioWords(edge.off / edge.on, lang)}
              </span>
            </div>
          )}
        </div>
      )}
    </Figure>
  );
}

/** The explorer: the model of one leg or of the whole edge, with the window length and the way Contexts are used as controls. */
export function TimeExplorer({ data, fill = false, initial }: { data: Dashboard; fill?: boolean; /** "edge" or a leg id to start with */ initial?: string }) {
  const { t, lang } = useLang();
  const verdict = timeVerdict(data);
  const entries = verdict.legs;
  const edge = entries.length > 1 ? combineModels(entries.map((entry) => entry.model)) : null;
  const [picked, setPicked] = useState<string>(initial ?? (edge ? "edge" : (entries[0]?.leg.id ?? "")));
  const shown = picked === "edge" && edge ? null : (entries.find((entry) => entry.leg.id === picked) ?? entries[0]);
  const model = shown ? shown.model : edge;
  const what = shown ? (entries.length > 1 ? pick(shown.leg.labelBi, lang).toLowerCase() : t("这一支", "the leg")) : t("整条边（各支合计）", "the edge (all legs)");
  const unfinished = entries.find((entry) => fepUnfinished(entry.leg.fep))?.leg.fep.stage ?? null;
  return (
    <div className={fill ? "flex h-full min-h-0 flex-col" : undefined}>
      {entries.length > 1 && (
        <div className="no-print flex flex-wrap items-center gap-x-4 gap-y-1 border-b border-rule px-4 py-2">
          <LegSwitch legs={entries.map((entry) => entry.leg)} leg={shown ? shown.leg.id : "edge"} onLeg={setPicked} id={fill ? "explorer-leg-stage" : "explorer-leg"} extra={edge ? ["edge", t("整条边", "edge")] : undefined} />
          {!fill && (
            <span className="text-[12px] text-ink-2">
              {shown
                ? t("两条线是这一支的模型；持平点来自结果文件（comparison.time_to_solution）。", "The two lines are the model of this leg; its break-evens are those of the result file (comparison.time_to_solution).")
                : t("两条线是各支模型之和；整条边的持平点由本页从各支的模型算出。", "The two lines are the sum of the legs' models; the break-even of the edge is computed on this page from the legs' models.")}
            </span>
          )}
        </div>
      )}
      <div className={fill ? "min-h-0 flex-1" : undefined}>
        <Solution key={`${picked}-${model?.n ?? 0}`} model={model} edge={edge} what={what} unfinished={typeof unfinished === "string" ? unfinished : null} voidReason={entries.length ? null : (data.fep_legs?.complex?.comparison?.void_reason ?? null)} fill={fill} />
      </div>
    </div>
  );
}

/**
 * The table twin of the explorer: the wall time of both arms at round window lengths, in both ways
 * of using Contexts, for the edge (or the one leg there is). The length that was run holds the
 * measured totals; every other row is the linear model.
 */
function ExplorerTable({ model, what }: { model: TimeModel; what: string }) {
  const { t } = useLang();
  const crossings = model.modes.map((mode) => model.breakEven[mode]).filter((ps): ps is number => isNum(ps) && ps > 0);
  const lengths = Array.from(new Set([model.productionPs, ...crossings, 20, 50, 100, 200, 500, 1000, 2000, 5000])).sort((a, b) => a - b);
  const mark = (mode: ContextMode) => (mode === "shared" ? t("每条路径每支一个 Context", "one Context per arm and leg") : t("每个窗口一个 Context", "one Context per window"));
  const table: TableSpec = {
    head: [t("每窗口采样长度", "Window length"), ...model.modes.flatMap((mode) => [`OFF, ${mark(mode)}`, `ON, ${mark(mode)}`, "OFF ÷ ON"]), t("这一行是什么", "What the row is")],
    rows: lengths.map((ps) => {
      const measuredHere = model.modes.some((mode) => isMeasuredPoint(model, ps, mode));
      const cells = model.modes.flatMap((mode) => {
        const [off, on] = isMeasuredPoint(model, ps, mode) ? [model.off.totals.all, model.on.totals.all] : [legSeconds(model, "off", ps, mode), legSeconds(model, "on", ps, mode)];
        return [duration(off), duration(on), times(off / on, off / on < 0.1 ? 3 : 2)];
      });
      const kind = measuredHere ? t(`实测（${mark(model.mode)}）；另一种用法是模型`, `measured (${mark(model.mode)}); the other way is the model`) : crossings.some((c) => Math.abs(c - ps) < 1e-9) ? t("持平点，线性外推", "a break-even, linear extrapolation") : t("线性外推", "linear extrapolation");
      return [simLength(ps), ...cells, kind];
    }),
  };
  return (
    <details className="group border-t border-rule">
      <summary className="flex cursor-pointer list-none flex-wrap items-baseline justify-between gap-x-4 gap-y-1 px-4 py-2.5 marker:content-none">
        <span className="text-[13px] font-semibold text-ink">
          {t("表格视图", "Table view")} <span className="font-normal text-ink-3">· {t(`${what}在若干窗口长度下的墙钟时间，两种 Context 用法`, `wall time of ${what} at round window lengths, both ways of using Contexts`)}</span>
        </span>
        <span className="label no-print border border-rule px-2 py-1.5 text-ink group-open:hidden">{t("展开表格", "show the table")}</span>
        <span className="label no-print hidden border border-rule px-2 py-1.5 text-ink group-open:inline">{t("收起表格", "hide the table")}</span>
      </summary>
      <div className="overflow-x-auto px-4 pb-3">
        <DataTable table={table} />
      </div>
    </details>
  );
}

export function TimeToSolution({ data }: { data: Dashboard }) {
  const { t, lang } = useLang();
  const verdict = timeVerdict(data);
  const entries = verdict.legs;
  const edge = entries.length > 1 ? combineModels(entries.map((entry) => entry.model)) : null;
  const tableModel = edge ?? entries[0]?.model ?? null;
  return (
    <Section
      id="time"
      no="08"
      title={t("求解时间", "Time to solution")}
      lead={t(
        "吞吐量不是全部：一条 FEP 边要等多久才出结果，还取决于每条路径在采样之前付出的时间。先看实测的总时间和它的构成，再用同一组数字的线性模型看别的窗口长度和别的 Context 用法。",
        "Throughput is not the whole answer: how long an FEP edge takes also depends on what each arm pays before it samples. First the measured totals and what they are made of, then a linear model of the same numbers for other window lengths and the other way of using Contexts.",
      )}
    >
      <div className="panel px-4 py-3">
        <FindingLine finding={verdict.finding} className="max-w-[112ch] text-[14.5px]" />
      </div>
      {!entries.length ? (
        <Empty what={t("这个数据集里没有 FEP 各支的计时拆分。", "No wall-time split of an FEP leg in this data set.")} command="bash in_env.sh python demo3_fep_on_off.py" />
      ) : (
        <>
          <TimeSplit entries={entries} />
          <div className="panel registered">
            <header className="border-b border-rule px-4 py-3">
              <h3 className="text-[15px] font-semibold text-ink">{t("探索器：窗口长度和 Context 的用法", "Explorer: window length and the way Contexts are used")}</h3>
              <p className="mt-0.5 text-[12.5px] leading-snug text-ink-3">
                {t(
                  "拖动每个窗口的采样长度，切换 Context 的用法（每条路径每支一个，或每个窗口一个）。实测的那一次运行用实心点标出；其余都是线性外推。",
                  "Drag the production length of a window and switch the way Contexts are used (one per arm and leg, or one per window). The run that was measured is marked with solid points; everything else is a linear extrapolation.",
                )}
                {isNum(verdict.lengthPs) ? ` ${t("实测长度：", "Measured at ")}${simLength(verdict.lengthPs)}${lang === "zh" ? "/窗口。" : " per window."}` : ""}
              </p>
            </header>
            <TimeExplorer data={data} />
            {tableModel && <ExplorerTable model={tableModel} what={entries.length > 1 && edge ? t("整条边（各支合计）", "the edge (all legs)") : t("这一支", "the leg")} />}
          </div>
        </>
      )}
    </Section>
  );
}
