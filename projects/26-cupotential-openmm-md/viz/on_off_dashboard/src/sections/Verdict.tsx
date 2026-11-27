/**
 * 01 Verdict. What the three demos say, each in one computed sentence:
 *   - MD throughput: the range of ON ÷ OFF over the CLEAN runs of the benchmark proteins, with the
 *     flagged runs named beside it (a flagged number never stands alone, and never stands as clean);
 *   - the relative binding free energy of the FEP edge with both engines against the experiment;
 *   - the time to solution of that edge;
 *   - the same physics (free trajectories) and the accuracy against the converged reference.
 * Every number here is picked from the result files; none is recomputed, and nothing about the
 * free-energy run is written by hand.
 */
import { ArrowRight } from "lucide-react";
import type { ReactNode } from "react";

import { Figure, TipFlags, TipRow, TipTitle, useTip } from "@/components/chart/Figure";
import type { TableSpec } from "@/components/chart/Figure";
import { NoteGlyph, WarnGlyph } from "@/components/chart/marks";
import { pick, useLang } from "@/i18n";
import { COLOR, PUBLISHED, boundsKinds, boundsWords, flagShort, flagText, minMax, speedupPoints } from "@/lib/derive";
import type { SpeedupPoint } from "@/lib/derive";
import { duration, fixed, int, isNum, sci, signed, simLength, times } from "@/lib/format";
import { allFlags } from "@/lib/quality";
import { linear } from "@/lib/scale";
import type { StructureSeries } from "@/lib/structure";
import type { Dashboard, Ensemble } from "@/lib/types";
import { accuracyVerdict, bindingVerdict, edgeCaveat, flaggedRunsWords, physicsVerdict, ratioWords, resolutionWords, speedVerdict, timeVerdict } from "@/lib/verdict";
import { legsOf } from "@/lib/derive";
import { rangeText } from "@/lib/words";
import { cn } from "@/lib/utils";
import { Empty, FindingLine, FitLine, FlagList, FlagTag, NoteTag, Quoted, Status, Verbatim } from "./kit";

/**
 * Every measured speedup of one ensemble as a forest plot: one row per system in the groups of the
 * result file, on one axis, against the published range for other GPUs. The mark is the speedup,
 * the dark bar the range of the single repeats, the pale bar the envelope.
 */
function SpeedupForest({ width, points, ensemble }: { width: number; points: SpeedupPoint[]; ensemble: Ensemble }) {
  const tip = useTip();
  const { t, lang } = useLang();
  const own = points.filter((p) => p.ensemble === ensemble);
  const groups = (["benchmark", "reference", "all"] as const).map((id) => ({ id, rows: own.filter((p) => p.group === id) })).filter((group) => group.rows.length > 0);
  const several = groups.length > 1;
  const top = 30;
  const rowH = 22;
  const headH = several ? 20 : 0;
  const left = width < 520 ? 96 : 150;
  const right = 78;
  const plotH = groups.reduce((sum, group) => sum + headH + group.rows.length * rowH, 0);
  // The axis follows the speedups themselves and the published range. An envelope that reaches
  // further is cut at the end of the axis and marked with an arrow, so that it cannot squeeze
  // every mark into a corner.
  const xMax = Math.max(4.5, Math.ceil(Math.max(PUBLISHED.high, ...own.map((p) => p.speedup * 1.12)) * 2) / 2);
  const xMin = Math.max(0, Math.min(2, Math.floor(Math.min(PUBLISHED.low, ...own.map((p) => p.speedup)) * 2) / 2 - 0.5));
  const sx = linear([xMin, xMax], [left, width - right], Math.max(3, Math.floor((width - left - right) / 70)), false);
  const clamp = (value: number) => Math.max(xMin, Math.min(xMax, value));
  const height = top + plotH + 36;
  const groupName = (id: (typeof groups)[number]["id"]) => (id === "benchmark" ? t("JACS / FEP+ 基准集", "JACS / FEP+ benchmark set") : id === "reference" ? t("参考体系", "reference systems") : "");
  let cursor = top;
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} className="chart block select-none overflow-visible" role="group" aria-label={t("每一个测得的加速比，每个体系一行", "Every measured speedup, one row per system")}>
      {/* the published numbers are for NPT on other GPUs: context behind the rows, not a target */}
      {ensemble === "npt" && <rect x={sx(PUBLISHED.low)} y={top} width={sx(PUBLISHED.high) - sx(PUBLISHED.low)} height={plotH} fill="var(--context)" stroke="var(--context-edge)" />}
      {ensemble === "npt" && (
        <text className="mark-label" x={sx(PUBLISHED.high)} y={top - 7} textAnchor="end" style={{ fontSize: 11 }}>
          {width < 620 ? t("NVIDIA 公布，其他 GPU", "published, other GPUs") : t(`NVIDIA 公布，另外七款 GPU（NPT）：${times(PUBLISHED.low)} 到 ${times(PUBLISHED.high)}`, `published, seven other GPUs (NPT): ${times(PUBLISHED.low)} to ${times(PUBLISHED.high)}`)}
        </text>
      )}
      {sx.ticks.map((tick) => (
        <g key={tick} transform={`translate(${sx(tick)},0)`}>
          <line y1={top} y2={top + plotH} stroke={tick === 1 ? "var(--axis)" : "var(--grid)"} />
          <text className="axis-text" y={top + plotH + 16} textAnchor="middle">
            {tick === 1 ? t("1× 持平", "1× parity") : `${tick}×`}
          </text>
        </g>
      ))}
      <line x1={left} x2={width - right} y1={top + plotH} y2={top + plotH} stroke="var(--axis)" />
      {groups.map((group) => {
        const head = cursor;
        cursor += headH;
        const start = cursor;
        cursor += group.rows.length * rowH;
        return (
          <g key={group.id}>
            {several && (
              <text className="axis-title" x={2} y={head + headH / 2} dy="0.34em" style={{ fill: "var(--ink)", letterSpacing: "0.05em" }}>
                {groupName(group.id)}
              </text>
            )}
            {group.rows.map((p, index) => {
              const y = start + index * rowH + rowH / 2;
              const flagged = p.flagItems.length > 0;
              const x = sx(p.speedup);
              const content = (
                <>
                  <TipTitle>
                    {pick(p.name, lang)} · {int(p.atoms)} {t("原子", "atoms")} · {p.ensemble.toUpperCase()}
                  </TipTitle>
                  <TipRow color={COLOR.ink} value={times(p.speedup)} label={t("ON ÷ OFF，所有计时块的中位数之比", "ON ÷ OFF, medians of the pooled timed blocks")} />
                  {p.perRepeat && <TipRow value={`${times(p.perRepeat[0])} – ${times(p.perRepeat[1])}`} label={t("单次重复的 ON ÷ OFF", "single repeats, ON ÷ OFF")} />}
                  <TipRow value={`${times(p.low)} – ${times(p.high)}`} label={t(`包络：两条路径的${p.kind === "min-max" ? "最慢/最快块" : "上下界"}交叉相除`, `envelope: ${boundsWords(p.kind, true)} of the two arms, opposed`)} />
                  <TipFlags flags={p.flagItems.map((flag) => flagText(flag, lang))} />
                  {p.notes.map((note) => (
                    <div key={note.code} className="mt-1 max-w-[340px]" style={{ color: "var(--tip-ink-2)" }}>
                      {t("备注：", "Note: ")}
                      {pick(note.text, lang)}
                    </div>
                  ))}
                </>
              );
              return (
                <g
                  key={p.system}
                  tabIndex={0}
                  role="img"
                  aria-label={`${pick(p.name, lang)}: ${times(p.speedup)}${flagged ? `. ${t("数据质量标记", "Data-quality flags")}: ${p.flagItems.map((flag) => flagText(flag, lang)).join("; ")}` : ""}`}
                  onPointerMove={(event) => tip.show(event.clientX, event.clientY, content)}
                  onPointerLeave={tip.hide}
                  onFocus={(event) => tip.showAt(event.currentTarget, content)}
                  onBlur={tip.hide}
                  className="group outline-none"
                >
                  <rect x={0} y={y - rowH / 2 + 1} width={width} height={rowH - 2} fill="var(--ink)" className="row-wash" />
                  <rect x={1} y={y - rowH / 2 + 1} width={width - 2} height={rowH - 2} className="row-focus" />
                  <text className="mark-label" x={several ? 10 : 2} y={y} dy="0.32em" style={{ fontWeight: 600, fill: "var(--ink)" }}>
                    {pick(p.name, lang)}
                    {left >= 150 && isNum(p.atoms) && (
                      <tspan className="axis-text" dx={7} style={{ fontWeight: 400 }}>
                        {int(p.atoms)}
                      </tspan>
                    )}
                  </text>
                  {isNum(p.low) && isNum(p.high) && (
                    <g opacity={0.18}>
                      <line x1={sx(clamp(p.low))} x2={sx(clamp(p.high))} y1={y} y2={y} stroke={COLOR.ink} strokeWidth={8} strokeLinecap={p.high > xMax ? "butt" : "round"} />
                      {p.high > xMax && <path d={`M${sx(xMax)},${y - 7}l9,7l-9,7Z`} fill={COLOR.ink} />}
                    </g>
                  )}
                  {p.perRepeat && <line x1={sx(clamp(p.perRepeat[0]))} x2={sx(clamp(p.perRepeat[1]))} y1={y} y2={y} stroke={COLOR.ink} strokeWidth={2} />}
                  {/* a flagged run is a hollow mark with the warning sign beside its number: it does not look like a clean one even without its colour */}
                  <circle cx={x} cy={y} r={5} fill={flagged ? "var(--surface)" : COLOR.ink} stroke={flagged ? COLOR.ink : "var(--surface)"} strokeWidth={2} />
                  {flagged && <WarnGlyph x={width - right + 20} y={y} size={12} />}
                  <text className="mark-value" x={width - 2} y={y} dy="0.32em" textAnchor="end" style={{ fontWeight: 600 }}>
                    {times(p.speedup)}
                  </text>
                </g>
              );
            })}
          </g>
        );
      })}
      <text className="axis-title" x={width - right} y={top + plotH + 32} textAnchor="end">
        {t("加速比，ON ÷ OFF", "speedup, ON ÷ OFF")}
      </text>
    </svg>
  );
}

/** One row of the ledger beside the headline: what was asked, the numbers, the computed sentence, and where the evidence is. */
function LedgerRow({ label, numbers, sentence, href, flagged, children }: { label: string; numbers: ReactNode; sentence: ReactNode; href: string; flagged?: boolean; children?: ReactNode }) {
  const { t } = useLang();
  return (
    <div className="border-t border-rule px-4 py-3 first:border-t-0">
      <div className="flex items-baseline justify-between gap-3">
        <div className="label">{label}</div>
        <a href={href} className="no-print flex shrink-0 items-center gap-1 text-[11px] text-ink-3 no-underline hover:text-ink">
          {t("证据", "evidence")}
          <ArrowRight size={11} aria-hidden />
        </a>
      </div>
      <div className="num mt-2 flex flex-wrap items-baseline gap-x-4 gap-y-1 text-[14px] font-semibold text-ink">{numbers}</div>
      {children}
      <p className="mt-1.5 text-[12.5px] leading-snug text-ink-2">
        {flagged && (
          <FlagTag className="flag-sm mr-1.5 align-middle">
            {t("带标记", "flagged")}
          </FlagTag>
        )}
        {sentence}
      </p>
    </div>
  );
}

/** A value with the arm's colour key in front: text stays ink, the key carries the identity. */
function ArmValue({ arm, children }: { arm: "off" | "on" | "ink"; children: ReactNode }) {
  return (
    <span className="inline-flex items-baseline gap-1.5 whitespace-nowrap">
      <span className="inline-block h-2 w-2 translate-y-[-1px] rounded-[1px]" style={{ background: arm === "ink" ? "var(--ink)" : arm === "off" ? "var(--off)" : "var(--on)" }} aria-hidden />
      <span className="font-sans text-[11.5px] font-normal text-ink-3">{arm === "ink" ? "" : arm.toUpperCase()}</span>
      {children}
    </span>
  );
}

export function Verdict({ data, structure, ensemble }: { data: Dashboard; structure: StructureSeries | null; ensemble: Ensemble }) {
  const { t, lang } = useLang();
  const { md } = data;
  const env = data.environment ?? md?.environment ?? data.md_validation?.environment;
  const speed = speedVerdict(data, ensemble);
  const binding = bindingVerdict(data);
  const time = timeVerdict(data);
  const physics = physicsVerdict(data.md_validation, structure);
  const accuracy = accuracyVerdict(md);
  const flags = allFlags(data);
  const all = speedupPoints(md);
  const kinds = boundsKinds(md);
  const legs = time.legs.map((entry) => entry.leg);

  const blocker = speed.blockers[0]?.id;
  const what = speed.blockers.length
    ? blocker === "page-sample"
      ? t("合成样例，不是测量", "synthetic sample, not a measurement")
      : blocker === "page-simulated"
        ? t("模拟运行，不是测量", "simulated run, not a measurement")
        : blocker === "md-incomplete"
          ? t("测量没有跑完", "from a run that did not finish")
          : t("快速模式，不是测量", "quick mode, not a measurement")
    : speed.clean.length && speed.flagged.length
      ? t("没有数据质量标记的测量", "runs without a data-quality flag")
      : speed.flagged.length
        ? t("没有干净的测量：这是带标记测量的范围", "no clean run: the range of the flagged ones")
        : t("全部测量", "all runs");

  const table: TableSpec = {
    head: [t("体系", "System"), t("组", "Group"), t("原子数", "Atoms"), t("系综", "Ensemble"), t("加速比 (×)", "Speedup (×)"), t("单次重复 (×)", "Single repeats (×)"), t("包络 (×)", "Envelope (×)"), t("数据质量标记", "Data-quality flags"), t("备注", "Notes")],
    rows: all.map((p) => [
      pick(p.name, lang),
      p.group === "benchmark" ? t("基准集", "benchmark set") : p.group === "reference" ? t("参考", "reference") : "",
      int(p.atoms),
      p.ensemble.toUpperCase(),
      fixed(p.speedup, 2),
      p.perRepeat ? rangeText(p.perRepeat) : "n/a",
      isNum(p.low) && isNum(p.high) ? `${fixed(p.low, 2)}–${fixed(p.high, 2)}` : "n/a",
      p.flagItems.map((flag) => flagText(flag, lang)).join("; ") || t("无", "none"),
      p.notes.map((note) => pick(flagShort(note.code), lang)).join("; ") || t("无", "none"),
    ]),
  };
  const figure = all.length ? (
          <Figure
            title={t("每一个测得的加速比", "Every measured speedup")}
            subtitle={t(`ON ÷ OFF，${ensemble.toUpperCase()}，每个体系一行：标记是加速比，深色线是单次重复的范围，浅色条是包络`, `ON ÷ OFF, ${ensemble.toUpperCase()}, one row per system: the mark is the speedup, the dark line the range of the single repeats, the pale bar the envelope`)}
            legend={[
              { label: t("加速比（计时块中位数之比）", "speedup (ratio of the medians)"), color: COLOR.ink, shape: "dot" },
              { label: t("单次重复的范围", "range of the single repeats"), color: COLOR.ink, shape: "line" },
              { label: t(`包络：${kinds.length === 1 && kinds[0] === "min-max" ? "两条路径最慢/最快块" : "两条路径上下界"}交叉相除`, `envelope: ${kinds.length === 1 ? boundsWords(kinds[0], true) : "bounds"} of the two arms, opposed`), color: COLOR.ink, shape: "band" },
              ...(all.some((p) => p.flagItems.length) ? [{ label: t("带数据质量标记的测量（空心）", "run with a data-quality flag (hollow)"), color: COLOR.ink, shape: "warn" as const }] : []),
            ]}
            table={table}
          >
            {(width) => <SpeedupForest width={width} points={all} ensemble={ensemble} />}
          </Figure>
  ) : (
    <Empty what={t("结果目录里没有 demo2 的结果。", "No demo2 result in the results directory.")} command="bash in_env.sh python demo2_md_on_off.py" />
        );
  const pm = (v: { value: number; sigma: number | null } | null) => (v ? `${signed(v.value, 2)} ± ${fixed(v.sigma, 2)}` : "n/a");
  // the time row is named after the legs that are there: one leg is not "the edge, all legs"
  const allLegs = legsOf(data);
  const missingLegs = (["complex", "solvent"] as const).filter((id) => !allLegs.some((leg) => leg.id === id));
  const timeLabel =
    time.legs.length === 1
      ? t(
          `求解时间，按基准测试计：只有${pick(time.legs[0].leg.labelBi, "zh")}${missingLegs.length ? `（缺${missingLegs.map((id) => (id === "complex" ? "复合物支" : "溶剂支")).join("、")}）` : ""}`,
          `Time to solution, as benchmarked: the ${time.legs[0].leg.label.toLowerCase()} only${missingLegs.length ? ` (the ${missingLegs.join(" and ")} leg is missing)` : ""}`,
        )
      : t("求解时间，按基准测试计：这条边（各支合计）", "Time to solution, as benchmarked: the edge, all legs");
  const flaggedRuns = flaggedRunsWords(md);
  const noted = speed.points.filter((p) => p.notes.length > 0);
  // The reference systems beside the headline, split the way the proteins are: a range that holds a
  // flagged run is never printed in a plain chip. "1.23×" for one run, "1.23–4.56×" for several.
  const others = { clean: speed.others.filter((p) => p.flagItems.length === 0), flagged: speed.others.filter((p) => p.flagItems.length > 0) };
  const spanOf = (list: SpeedupPoint[]) => `${rangeText(minMax(list.map((p) => p.speedup)))}×`;
  const nOthers = speed.others.length;
  const othersText = !others.flagged.length
    ? t(`参考体系 ${nOthers} 个：${spanOf(speed.others)}`, `${nOthers} reference ${nOthers === 1 ? "system" : "systems"}: ${spanOf(speed.others)}`)
    : others.clean.length
      ? t(
          `参考体系 ${nOthers} 个：${others.clean.length} 个干净 ${spanOf(others.clean)}，${others.flagged.length} 个带标记 ${spanOf(others.flagged)}`,
          `${nOthers} reference systems: ${others.clean.length} clean ${spanOf(others.clean)}, ${others.flagged.length} flagged ${spanOf(others.flagged)}`,
        )
      : t(`参考体系 ${nOthers} 个，${nOthers === 1 ? "" : "全部"}带标记：${spanOf(others.flagged)}`, `${nOthers} reference ${nOthers === 1 ? "system, flagged" : "systems, all flagged"}: ${spanOf(others.flagged)}`);

  return (
    <section id="verdict" aria-label={t("结论", "Verdict")} className="scroll-mt-16 pt-8" data-report-section>
      <div className="ruler" />
      {/* two columns that do not force each other's height: headline and forest plot left, ledger and data quality right */}
      <div className="mt-5 grid gap-5 xl:grid-cols-[minmax(0,7fr)_minmax(0,5fr)] xl:items-start">
        <div className="flex min-w-0 flex-col gap-5">
        {/* ---- the headline: MD throughput ---- */}
        <div className="panel registered flex min-w-0 flex-col px-6 pb-5 pt-5">
          <div className="label leading-relaxed">
            01 · {t("结论", "Verdict")} · {t("MD 吞吐量，cuPotential ON ÷ OFF", "MD throughput, cuPotential ON ÷ OFF")} · {speed.benchmark ? t("JACS / FEP+ 基准集", "JACS / FEP+ benchmark set") : t("全部体系", "all systems")} · {ensemble.toUpperCase()} · {what}
          </div>
          {speed.lead ? (
            <>
              {/*
                One line at any width and for any range: the font size follows the text. A number
                that is not a clean result (no run without a flag, an unfinished or quick run, a
                simulated run, the sample) is drawn hollow behind the warning sign, so that a
                photograph of the number alone cannot pass for a result.
              */}
              <FitLine max={118} min={30} className={cn("mt-3 font-extrabold leading-[0.92] tracking-[-0.035em]", speed.hollow ? "hero-hollow" : "text-ink")}>
                {speed.hollow && (
                  <svg viewBox="0 0 26 24" className="mr-[0.12em] inline-block h-[0.46em] w-[0.5em] align-[0.1em]" role="img" aria-label={t("不是干净的结果", "not a clean result")}>
                    <WarnGlyph x={13} y={12.5} size={22} />
                  </svg>
                )}
                {rangeText(speed.lead)}
                <span className="font-bold tracking-normal">×</span>
              </FitLine>
              <div className="mt-3 flex flex-wrap items-center gap-x-2 gap-y-1.5">
                {speed.blockers.map((flag) => (
                  <FlagTag key={flag.id} severity="crit">
                    {flag.id === "page-sample" ? t("合成样例，不是测量", "synthetic sample, not a measurement") : flag.id === "page-simulated" ? t("模拟运行", "simulated run") : flag.id === "md-incomplete" ? t("测量没有跑完", "the run did not finish") : t("快速模式，不是测量", "quick mode, not a measurement")}
                  </FlagTag>
                ))}
                <span className="chip chip-good">
                  {t(`${speed.points.length} 次测量里 ${speed.clean.length} 次干净`, `${speed.clean.length} of ${speed.points.length} ${speed.points.length === 1 ? "run" : "runs"} clean`)}
                </span>
                {/* data-chip-group: which runs a chip of this panel is about; the page check holds every range against the flags of those runs */}
                {speed.flagged.length > 0 && (
                  <span className="contents" data-chip-group={speed.benchmark ? "benchmark" : "all"}>
                    <FlagTag>
                      {speed.cleanRange
                        ? t(`另有 ${speed.flagged.length} 次带标记：${rangeText(speed.flaggedRange)}×，不计入上面的数字`, `${speed.flagged.length} more ${speed.flagged.length === 1 ? "run is" : "runs are"} flagged: ${rangeText(speed.flaggedRange)}×, not in the number above`)
                        : t(speed.points.length === 1 ? "这一次测量带数据质量标记" : `${speed.points.length} 次测量全部带数据质量标记`, speed.points.length === 1 ? "the one run carries a data-quality flag" : `all ${speed.points.length} runs carry a data-quality flag`)}
                    </FlagTag>
                  </span>
                )}
                {nOthers > 0 && (
                  <span className="contents" data-chip-group="reference">
                    {others.flagged.length ? <FlagTag>{othersText}</FlagTag> : <span className="chip">{othersText}</span>}
                  </span>
                )}
                <a href="#quality" className="no-print text-[12px] text-ink-2 underline decoration-rule underline-offset-2 hover:text-ink hover:decoration-ink">
                  {t("哪些带标记", "what is flagged")}
                </a>
              </div>
              <FindingLine finding={{ ...speed.finding, flagged: false }} className="mt-4 max-w-[78ch] text-[15px] !font-medium !leading-relaxed" />
              {noted.length > 0 && (
                <div className="mt-3">
                  <NoteTag>
                    {t(
                      `备注（不是数据质量标记）：${noted.length} 次测量里两条路径的 GPU 核心频率相差超过 demo2 的容差；${env?.gpu_clocks_locked === true ? "频率已锁定" : env?.gpu_clocks_locked === false ? "频率没有锁定" : "结果文件没有记录频率是否锁定"}，两条路径的频率和整板功率都列在第 03 节。`,
                      `Note, not a data-quality flag: in ${noted.length} of these runs the GPU core clocks of the two arms differ by more than demo2's tolerance; ${env?.gpu_clocks_locked === true ? "the clocks were locked" : env?.gpu_clocks_locked === false ? "the clocks were not locked" : "the result files do not record whether the clocks were locked"}, and both arms' clocks and board power are in section 03.`,
                    )}{" "}
                    <a href="#scaling" className="no-print underline decoration-rule underline-offset-2 hover:text-ink">
                      {t("见 GPU 行为", "see GPU behaviour")}
                    </a>
                  </NoteTag>
                </div>
              )}
            </>
          ) : (
            <p className="mt-4 text-[18px] font-semibold text-ink">{pick(speed.finding.text, lang)}</p>
          )}
          <dl className="mt-auto grid grid-cols-2 gap-x-6 gap-y-3 pt-5 sm:grid-cols-4">
            {(
              [
                [t("测量所用 GPU", "Measured on"), env?.gpu?.name ? <Verbatim key="gpu">{env.gpu.name}</Verbatim> : undefined],
                [t("驱动", "Driver"), env?.gpu?.driver],
                [t("OpenMM · 插件", "OpenMM · plugin"), [env?.openmm, env?.plugin?.replace("nv_openmm_plugin ", "plugin ")].filter(Boolean).join(" · ") || undefined],
                [t("精度 · 平台", "Precision · platform"), [env?.precision, env?.platform, env?.wsl ? "WSL2" : undefined].filter(Boolean).join(" · ") || undefined],
              ] as [string, ReactNode][]
            ).map(([key, value]) => (
              <div key={key} className="min-w-0 border-t border-rule pt-3">
                <dt className="label">{key}</dt>
                <dd className="mt-1.5 break-words text-[13px] font-medium leading-snug text-ink">{value ?? "n/a"}</dd>
              </div>
            ))}
          </dl>
        </div>

        {figure}
        </div>

        <div className="flex min-w-0 flex-col gap-5">
        {/* ---- the ledger: free energy, time to solution, physics, accuracy ---- */}
        <div className="panel flex min-w-0 flex-col">
          <LedgerRow
            label={t("相对结合自由能 ΔΔG，对比实验", "Binding free energy ΔΔG, against experiment")}
            href="#binding"
            flagged={binding.finding.flagged}
            sentence={pick(binding.off || binding.on ? edgeCaveat(legs.length ? legs : []) : binding.finding.text, lang)}
            numbers={
              binding.off || binding.on ? (
                <>
                  <ArmValue arm="off">{pm(binding.off)}</ArmValue>
                  <ArmValue arm="on">{pm(binding.on)}</ArmValue>
                  <span className="whitespace-nowrap">
                    <span className="font-sans text-[11.5px] font-normal text-ink-3">{t("实验 ", "exp. ")}</span>
                    {binding.experiment !== null ? signed(binding.experiment, 2) : "n/a"}
                  </span>
                  <span className="font-sans text-[11.5px] font-normal text-ink-3">kcal/mol</span>
                </>
              ) : (
                <span className="text-ink-3">n/a</span>
              )
            }
          >
            {(binding.off || binding.on) && (
              <div className="mt-1 flex flex-wrap items-baseline gap-x-4 text-[12px] text-ink-2">
                <span>
                  ON − OFF = <span className="num text-ink">{binding.difference !== null ? signed(binding.difference, 2) : "n/a"}</span> kcal/mol
                  {binding.differenceSigma !== null && (
                    <>
                      {" "}
                      = <span className="num font-semibold text-ink">{fixed(binding.differenceSigma, 1)} σ</span>
                    </>
                  )}
                </span>
                {binding.agree !== null && <Status kind={binding.agree ? "good" : "warn"}>{binding.agree ? t("两个引擎在 2σ 之内", "the two engines agree within 2 σ") : t("两个引擎相差超过 2σ", "the two engines differ by more than 2 σ")}</Status>}
                {resolutionWords(binding.combinedSigma, "kcal/mol") && (
                  <span className="basis-full" data-sigma-size>
                    {pick(resolutionWords(binding.combinedSigma, "kcal/mol") as { zh: string; en: string }, lang)}
                  </span>
                )}
              </div>
            )}
          </LedgerRow>
          <LedgerRow
            label={timeLabel}
            href="#time"
            flagged={time.finding.flagged}
            sentence={pick(time.finding.text, lang)}
            numbers={
              time.off !== null && time.on !== null ? (
                <span data-ratio-row="verdict-edge" className="flex flex-wrap items-baseline gap-x-4 gap-y-1">
                  <ArmValue arm="off">
                    <span data-ratio="off">{duration(time.off)}</span>
                  </ArmValue>
                  <ArmValue arm="on">
                    <span data-ratio="on">{duration(time.on)}</span>
                  </ArmValue>
                  <span className="whitespace-nowrap">
                    <span className="font-sans text-[11.5px] font-normal text-ink-3">OFF ÷ ON </span>
                    <span data-ratio="value">{time.ratio !== null ? times(time.ratio) : "n/a"}</span>
                  </span>
                  <span className="font-sans text-[11.5px] font-normal text-ink-3">
                    {time.ratio !== null ? ratioWords(time.ratio, lang) : ""}
                    {time.lengthPs !== null ? ` · ${t("实测", "measured at")} ${simLength(time.lengthPs)}${t("/窗口", " per window")}` : ""}
                  </span>
                </span>
              ) : (
                <span className="text-ink-3">n/a</span>
              )
            }
          />
          <LedgerRow
            label={t("是不是同样的物理：两条自由轨迹", "Same physics: the two free trajectories")}
            href="#physics"
            flagged={physics.finding.flagged}
            sentence={pick(physics.finding.text, lang)}
            numbers={
              <>
                <span className="whitespace-nowrap">
                  ΔT {isNum(physics.dT) ? `${signed(physics.dT, 2)} K` : "n/a"}
                  {physics.sigmaT !== null && <span className="font-normal text-ink-2"> ({fixed(physics.sigmaT, 1)} σ)</span>}
                </span>
                <span className="whitespace-nowrap">
                  Δρ {isNum(physics.dRho) ? `${signed(physics.dRho, 4)} g/mL` : "n/a"}
                  {physics.sigmaRho !== null && <span className="font-normal text-ink-2"> ({fixed(physics.sigmaRho, 1)} σ)</span>}
                </span>
                {isNum(physics.rmsdOff) && isNum(physics.rmsdOn) && (
                  <span className="whitespace-nowrap">
                    Cα RMSD {fixed(physics.rmsdOff, 2)} / {fixed(physics.rmsdOn, 2)} Å
                  </span>
                )}
              </>
            }
          />
          <LedgerRow
            label={t("精度：对收敛参考的力误差", "Accuracy: force error against the converged reference")}
            href="#agreement"
            sentence={<Quoted text={pick(accuracy.finding.text, lang)} quotes={accuracy.finding.quotes} />}
            numbers={
              accuracy.withReference ? (
                <>
                  <ArmValue arm="off">{sci(accuracy.off, 2)}</ArmValue>
                  <ArmValue arm="on">{sci(accuracy.prolate, 2)}</ArmValue>
                  <span className="font-sans text-[11.5px] font-normal text-ink-3">{t("相对力 RMSE", "relative force RMSE")}</span>
                </>
              ) : (
                <span className="whitespace-nowrap">
                  {sci(accuracy.force)} <span className="font-sans text-[11.5px] font-normal text-ink-3">{t("ON 对 OFF，相对力 RMSE", "ON against OFF, relative force RMSE")}</span>
                </span>
              )
            }
          />
        </div>

        <div id="quality" className="panel flex scroll-mt-16 flex-col">
          <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 border-b border-rule px-4 py-3">
            <h3 className="text-[15px] font-semibold text-ink">{t("数据质量", "Data quality")}</h3>
            {flags.length > 0 ? (
              <FlagTag severity={flags.some((f) => f.severity === "crit") ? "crit" : "warn"}>
                {flaggedRuns ? pick(flaggedRuns, lang) : t(`${flags.length} 项`, `${flags.length} ${flags.length === 1 ? "entry" : "entries"}`)}
                {flaggedRuns && flags.length > (speed.flagged.length || 0) ? t(`；列表共 ${flags.length} 项`, `; ${flags.length} entries in the list`) : ""}
              </FlagTag>
            ) : (
              <Status kind="good">{t("没有标记", "no flag raised")}</Status>
            )}
          </div>
          <div className="max-h-[300px] flex-1 overflow-y-auto px-4" tabIndex={flags.length > 4 ? 0 : undefined} role={flags.length > 4 ? "region" : undefined} aria-label={flags.length > 4 ? t("数据质量标记", "Data-quality flags") : undefined}>
            {flags.length > 0 ? (
              <FlagList flags={flags} />
            ) : (
              <p className="py-3 text-[12.5px] leading-relaxed text-ink-2">
                {t(
                  "每当一次测量不干净，运行都会记下标记；这一次没有：每次 MD 测量都是干净的，没有 FEP 窗口被标记或被剔除，所有运行都跑完了，等待预算没有用完，也没有模拟运行。",
                  "The runs record a flag whenever a measurement is not clean, and none did: every MD run is clean, no FEP window is flagged or left out of the comparison, all runs finished, no wait budget ran out, and nothing was simulated.",
                )}
              </p>
            )}
          </div>
          <p className="border-t border-rule px-4 py-2 text-[11.5px] leading-snug text-ink-3">
            {t(
              "标记是结果文件自己记下的“这个数字不干净”；带标记的数字在页面各处都带着警示符号。备注（例如两条路径的 GPU 频率相差超过 demo2 的容差）是运行在数字旁边记下的条件，用灰色的 ⓘ 标出，不算数据质量标记。",
              "A flag is the result file's own record that a number is not clean; a flagged number wears the warning sign wherever it is printed. A note (the GPU clocks of the two arms differ by more than demo2's tolerance, for example) is a condition the run records beside its numbers: it wears the grey note sign and is not a data-quality flag.",
            )}
            <svg width="14" height="12" className="ml-1 inline-block align-[-2px]" aria-hidden>
              <NoteGlyph x={7} y={6} size={11} />
            </svg>
          </p>
        </div>
        </div>
      </div>
    </section>
  );
}
