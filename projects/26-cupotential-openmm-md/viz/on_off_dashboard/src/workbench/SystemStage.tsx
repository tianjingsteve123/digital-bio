/**
 * The stage for one system of the MD benchmark (demo2): the protein as a cartoon with its measured
 * rates, the residue strip, a rate bar for the two arms, and three charts an expert can audit:
 * how much every timed block of each arm strays from that arm's median (the wobble), the speedup
 * of every repeat against NVIDIA's published range, and each engine's force error against the
 * converged reference.
 */
import { AlertTriangle, Check } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";
import { PUBLISHED } from "@/lib/derive";
import { fixed, int, isNum, nsPerDay, sci, times } from "@/lib/format";
import type { MdBlock, StructuresBlock } from "@/lib/types";
import type { MolViewHandle } from "@/mol/api";
import { MolView } from "@/mol/MolView";
import { parsePdb, polymerResidues } from "@/mol/pdb";
import { useSecondaryStructure } from "@/mol/useSecondaryStructure";
import { Quoted, Verbatim } from "@/sections/kit";

import { MiniBars, MiniChart } from "./charts";
import type { MiniSeries } from "./charts";
import { chainLabels, chainWords, numberingOf, pocketInFileNumbers, referenceTitle, span, systemSentence } from "./model";
import type { SystemItem } from "./model";
import { ResidueStrip, displayNumber } from "./ResidueStrip";
import { ArmLegend, StageFrame, baseViewState } from "./stage";
import type { StageCommon } from "./stage";
import { useBox } from "./ui";

function median(values: number[]): number | null {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** The two rates on one axis from zero, each with its low-to-high bounds. */
function RateBar({ item }: { item: SystemItem }) {
  const { t } = useLang();
  const [ref, box] = useBox<HTMLDivElement>();
  const run = item.run;
  const rows = (["off", "on"] as const).map((key) => ({ key, arm: run?.[key] }));
  const max = Math.max(...rows.flatMap(({ arm }) => [arm?.ns_per_day, arm?.ns_per_day_high].filter(isNum)), 0);
  const labelW = 54;
  const valueW = 196;
  const plotW = Math.max(40, box.width - labelW - valueW - 24);
  const kind = run?.on?.bounds_kind ?? run?.off?.bounds_kind;
  return (
    <div className="wb-ratebar" ref={ref}>
      {box.width > 0 && max > 0 && (
        <svg width={box.width} height={50} viewBox={`0 0 ${box.width} 50`} className="chart block" role="img" aria-label={t("两条路径的吞吐，同一坐标轴", "Throughput of the two arms on one axis")}>
          {rows.map(({ key, arm }, i) => {
            const y = 5 + i * 20;
            const value = arm?.ns_per_day;
            const w = isNum(value) ? (value / max) * plotW : 0;
            const [low, high] = [arm?.ns_per_day_low, arm?.ns_per_day_high];
            return (
              <g key={key} transform={`translate(12,0)`}>
                <text className="axis-text" x={labelW - 8} y={y + 7} dy="0.32em" textAnchor="end" style={{ fill: "var(--ink)", fontWeight: 600 }}>
                  {key.toUpperCase()}
                </text>
                <line x1={labelW} x2={labelW + plotW} y1={y + 7} y2={y + 7} stroke="var(--grid)" />
                {w > 0 && <path d={`M${labelW},${y + 1} h${Math.max(0, w - 3)} a3,3 0 0 1 3,3 v6 a3,3 0 0 1 -3,3 h${-Math.max(0, w - 3)} z`} fill={key === "off" ? "var(--off)" : "var(--on)"} />}
                {isNum(low) && isNum(high) && (
                  <g stroke="var(--ink)" strokeWidth={1.4}>
                    <line x1={labelW + (low / max) * plotW} x2={labelW + (high / max) * plotW} y1={y + 7} y2={y + 7} />
                    <line x1={labelW + (low / max) * plotW} x2={labelW + (low / max) * plotW} y1={y + 3} y2={y + 11} />
                    <line x1={labelW + (high / max) * plotW} x2={labelW + (high / max) * plotW} y1={y + 3} y2={y + 11} />
                  </g>
                )}
                <text className="mark-value" x={labelW + plotW + 10} y={y + 7} dy="0.32em">
                  {nsPerDay(value)} ns/day
                  <tspan style={{ fill: "var(--ink-3)", fontSize: 11 }}>{isNum(low) && isNum(high) ? `  ${nsPerDay(low)}–${nsPerDay(high)}` : ""}</tspan>
                </text>
              </g>
            );
          })}
          <line x1={12 + labelW} x2={12 + labelW} y1={2} y2={44} stroke="var(--axis)" />
        </svg>
      )}
      <span className="wb-ratebar-note">
        {kind === "min-max"
          ? t("条：所有计时块的中位数；须：最慢到最快的计时块", "bar: median of all timed blocks; whisker: slowest to fastest timed block")
          : kind === "p05-p95"
            ? t("条：所有计时块的中位数；须：p05 到 p95", "bar: median of all timed blocks; whisker: p05 to p95")
            : t("条：所有计时块的中位数", "bar: median of all timed blocks")}
      </span>
    </div>
  );
}

/**
 * What stands on the stage when a system has no macromolecule to draw (a reference system, or a
 * protein whose structure is not in the data): what was timed, in full. Every timed block of each
 * arm in run order, in ns/day, with the pooled median as a line; the dotted rules part the repeats.
 */
function BlocksHero({ item, why }: { item: SystemItem; why: ReactNode }) {
  const { t } = useLang();
  const [ref, box] = useBox<HTMLDivElement>();
  const arms = (["on", "off"] as const).flatMap((key) => {
    const arm = item.run?.[key];
    const values = (arm?.blocks_ns_per_day ?? []).filter(isNum);
    if (!arm || !values.length) return [];
    const perRepeat = arm.repeats?.[0]?.n_blocks ?? 0;
    const separators: number[] = [];
    if (isNum(perRepeat) && perRepeat > 0) for (let at = perRepeat; at < values.length; at += perRepeat) separators.push(at + 0.5);
    return [{ key, arm, values, separators }];
  });
  const height = Math.max(70, Math.floor((box.height - 92) / Math.max(1, arms.length)) - 40);
  return (
    <div className="wb-view-plain" ref={ref}>
      <div className="wb-view-why">
        <span className="label">{t("没有可画的大分子", "no macromolecule to draw")}</span>
        <p>{why}</p>
      </div>
      {box.height > 0 &&
        arms.map(({ key, arm, values, separators }) => (
          <MiniChart
            key={key}
            title={t(`${key.toUpperCase()}：每个计时块的吞吐，ns/day`, `${key.toUpperCase()}: throughput of every timed block, ns/day`)}
            series={[{ key, label: key.toUpperCase(), color: key === "off" ? "var(--off)" : "var(--on)", x: values.map((_, i) => i + 1), y: values, kind: "line-points" }]}
            xDomain={[0.5, values.length + 0.5]}
            xTitle={t("块", "block")}
            xDigits={0}
            separators={separators}
            refs={isNum(arm.ns_per_day) ? [{ y: arm.ns_per_day, label: t(`中位数 ${nsPerDay(arm.ns_per_day)}`, `median ${nsPerDay(arm.ns_per_day)}`) }] : []}
            xLabel={(x) => t(`第 ${fixed(x, 0)} 块`, `block ${fixed(x, 0)}`)}
            idle={isNum(arm.ns_per_day_low) && isNum(arm.ns_per_day_high) ? t(`最慢 ${nsPerDay(arm.ns_per_day_low)} · 最快 ${nsPerDay(arm.ns_per_day_high)} · 按运行顺序`, `slowest ${nsPerDay(arm.ns_per_day_low)} · fastest ${nsPerDay(arm.ns_per_day_high)} · in run order`) : ""}
            height={height}
          />
        ))}
      {arms.length === 0 && <p className="mt-3 text-[12.5px] text-ink-3">{t("这个体系没有计时块。", "No timed blocks for this system.")}</p>}
    </div>
  );
}

export function SystemStage({ item, md, structures, theme, display, onApi, onCapabilities, onUses, onSpinEnd, onInspector }: StageCommon & { item: SystemItem; md: MdBlock | null | undefined; structures?: StructuresBlock | null }) {
  const { t, lang } = useLang();
  const handleRef = useRef<MolViewHandle | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const title = item.group === "protein" ? item.title : lang === "zh" ? referenceTitle(item).zh : referenceTitle(item).en;
  const sentence = systemSentence(item, title);
  const run = item.run;
  const pdb = item.structure?.pdb ?? null;

  const parsed = useMemo(() => (pdb ? parsePdb(pdb) : null), [pdb]);
  const residues = useMemo(() => (parsed ? polymerResidues(parsed) : []), [parsed]);
  const ss = useSecondaryStructure(pdb, residues);
  const structure = useMemo(() => (pdb ? { id: `target:${item.id}`, title: item.title, pdb } : null), [pdb, item.id, item.title]);

  // the chains of the structure: a benchmark "protein" can be a complex of several, and the stage says so
  const chains = useMemo(() => chainLabels(item.id, item.structure?.chains), [item.id, item.structure]);
  const several = new Set(residues.map((r) => r.chain)).size > 1;
  // the link to the numbering the binding site uses (the crystal numbering), when the data gives one for this system
  const numbering = useMemo(() => numberingOf(structures, item.id), [structures, item.id]);
  const pocket = useMemo(() => {
    const keys = new Set(residues.map((r) => r.key));
    return pocketInFileNumbers(structures, numbering).filter((key) => keys.has(key));
  }, [structures, numbering, residues]);
  // the termini of every chain: "N" and "C" for one chain, "N·A" ... for several
  const termini = useMemo(() => {
    const out: { key: string; text: string }[] = [];
    residues.forEach((residue, i) => {
      if (i === 0 || residues[i - 1].chain !== residue.chain) out.push({ key: residue.key, text: several ? `N·${residue.chain}` : "N" });
      if (i === residues.length - 1 || residues[i + 1].chain !== residue.chain) out.push({ key: residue.key, text: several ? `C·${residue.chain}` : "C" });
    });
    return out;
  }, [residues, several]);

  const state = useMemo(() => ({ ...baseViewState(theme, display, "secondary"), highlight: hover, labels: display.labels ? termini : [] }), [theme, display, hover, termini]);

  useEffect(() => {
    onUses({ structure: Boolean(pdb), pocket: false, property: false, chains: several, labels: true });
  }, [onUses, pdb, several]);

  useEffect(() => {
    onApi({
      png: async () => (handleRef.current ? [{ name: `${item.id}_view.png`, dataUrl: await handleRef.current.toPng(2, `${title} · ${item.description ?? ""}`.replace(/ · $/, "")) }] : []),
      pdb: () => (pdb ? [{ name: `${item.id}_protein_heavy_atoms.pdb`, text: pdb }] : []),
      resetView: () => handleRef.current?.focus({ all: true }, 300),
    });
    return () => onApi(null);
  }, [onApi, item.id, item.description, title, pdb]);

  // ---- the three charts ----
  const blocks = useMemo(() => {
    const series: MiniSeries[] = [];
    let perRepeat = 0;
    for (const key of ["off", "on"] as const) {
      const arm = run?.[key];
      const values = (arm?.blocks_ns_per_day ?? []).filter(isNum);
      const mid = median(values);
      if (!values.length || !isNum(mid) || mid <= 0) continue;
      perRepeat = Math.max(perRepeat, arm?.repeats?.[0]?.n_blocks ?? 0);
      series.push({ key, label: key.toUpperCase(), color: key === "off" ? "var(--off)" : "var(--on)", x: values.map((_, i) => i + 1), y: values.map((v) => 100 * (v / mid - 1)), kind: "line-points" });
    }
    const n = Math.max(0, ...series.map((s) => s.x.length));
    const separators: number[] = [];
    if (perRepeat > 0) for (let at = perRepeat; at < n; at += perRepeat) separators.push(at + 0.5);
    return { series, separators, n };
  }, [run]);

  const repeats = useMemo(() => {
    const values = (run?.speedup_per_repeat ?? []).filter(isNum);
    return values.length ? [{ key: "speedup", label: "ON ÷ OFF", color: "var(--ink)", x: values.map((_, i) => i + 1), y: values, kind: "line-points" as const }] : [];
  }, [run]);

  const reference = item.system.accuracy?.reference;
  const bars = [
    { label: "OFF", value: reference?.off_rel_force_rmse, color: "var(--off)", text: sci(reference?.off_rel_force_rmse) },
    { label: "ON Prolate", value: reference?.on_prolate_rel_force_rmse, color: "var(--on)", text: sci(reference?.on_prolate_rel_force_rmse) },
    { label: "ON PME", value: reference?.on_pme_rel_force_rmse, color: "var(--on-soft)", text: sci(reference?.on_pme_rel_force_rmse) },
  ];

  const flags = item.marks.filter((m) => m.kind === "flag");
  const envelope = span(run?.speedup_low, run?.speedup_high);
  const groupWords = item.group === "protein" ? t("JACS / FEP+ 基准集", item.system.group ?? "benchmark protein") : t("参考体系", "reference system");

  return (
    <StageFrame overline={`${groupWords} · ${item.ensemble ? item.ensemble.toUpperCase() : "MD"}`} title={title} sentence={lang === "zh" ? sentence.zh : sentence.en} flagged={item.quality === "flagged"} onInspector={onInspector}>
      <div className="wb-view">
        {structure ? (
          <MolView
            structure={structure}
            state={state}
            onHandle={(handle) => {
              handleRef.current = handle;
              onCapabilities(handle?.capabilities ?? null);
            }}
            onSpinEnd={onSpinEnd}
            onHover={(hit) => setHover(hit && !hit.hetero ? hit.key : null)}
            showChain={several}
            displayResid={numbering ? (hit) => displayNumber(hit, numbering) : undefined}
            label={t(`${title} 的蛋白结构，卡通表示`, `The protein structure of ${title}, as a cartoon`)}
          />
        ) : (
          <BlocksHero
            item={item}
            why={<Quoted text={`${(item.description ?? title).replace(/\b\d{5,}\b/g, (digits) => int(Number(digits)))}${item.group === "protein" ? t("：数据里没有它的结构，所以这里画的是测到的东西本身。", ": the data holds no structure for it, so the stage shows what was timed instead.") : t("：参考体系，只有溶剂，或者它的结构没有随页面保存；这里画的是测到的东西本身。", ": a reference system; it is solvent only, or its structure is not stored with the page. The stage shows what was timed instead.")}`} quotes={item.description ? [item.description.replace(/\b\d{5,}\b/g, (digits) => int(Number(digits)))] : undefined} />}
          />
        )}
        <div className="hud hud-tl">
          {item.structure && <div className="hud-label">{item.description ? <Verbatim>{item.description}</Verbatim> : groupWords}</div>}
          {item.structure && (
            <div className="hud-sub" data-chains={chains.length}>
              {lang === "zh" ? chainWords(item.id, item.structure, residues.length).zh : chainWords(item.id, item.structure, residues.length).en}
              {isNum(item.atoms) ? ` · ${t("体系共", "system of")} ${int(item.atoms)} ${t("个原子（水和离子未画出）", "atoms (water and ions not drawn)")}` : ""}
            </div>
          )}
        </div>
        {isNum(run?.speedup) && (
          <div className="hud hud-tr text-right">
            <div className="hud-big">{times(run.speedup)}</div>
            <div className="hud-label mt-1">
              ON ÷ OFF{envelope ? ` · ${t("包络", "envelope")} ${envelope}×` : ""}
            </div>
            <div className="mt-1.5 flex justify-end">
              {item.quality === "clean" ? (
                <span className="quality quality-clean">
                  <Check size={11} strokeWidth={3} aria-hidden /> {t("干净", "clean")}
                </span>
              ) : item.quality === "flagged" ? (
                <span className="quality quality-flagged">
                  <AlertTriangle size={11} strokeWidth={2.6} aria-hidden /> {flags.length} {t("个标记", flags.length === 1 ? "flag" : "flags")}
                </span>
              ) : null}
            </div>
          </div>
        )}
      </div>
      {residues.length > 0 && (
        <ResidueStrip
          byChainPosition={display.color === "index"}
          byChain={display.color === "chain"}
          residues={residues}
          ss={ss}
          theme={theme}
          chains={chains}
          numbering={numbering}
          marked={pocket}
          markedLabel={pocket.length ? t("口袋", "pocket") : undefined}
          active={hover}
          onHover={setHover}
          onPick={(key) => handleRef.current?.focus({ residues: [key] }, 300)}
        />
      )}
      <RateBar item={item} />
      <ArmLegend>
        <span className="text-ink-3">
          {isNum(md?.settings?.repeats) && isNum(md?.settings?.n_blocks) ? t(`每条路径 ${md.settings.repeats} 次重复 × ${md.settings.n_blocks} 个计时块，交替顺序`, `${md.settings.repeats} repeats × ${md.settings.n_blocks} timed blocks per arm, in balanced order`) : ""}
        </span>
      </ArmLegend>
      <div className="wb-charts">
        <MiniChart
          title={t("计时块相对本路径中位数的偏离，%", "timed blocks, % from the arm's median")}
          series={blocks.series}
          xDomain={[0.5, Math.max(1.5, blocks.n + 0.5)]}
          xTitle={t("块", "block")}
          xDigits={0}
          separators={blocks.separators}
          refs={[{ y: 0, label: "" }]}
          xLabel={(x) => t(`第 ${fixed(x, 0)} 块`, `block ${fixed(x, 0)}`)}
          idle={blocks.separators.length ? t("虚线：重复之间", "dotted: between repeats") : ""}
          empty={t("没有计时块", "no timed blocks")}
        />
        <MiniChart
          title={t("每次重复的加速比，ON ÷ OFF", "speedup per repeat, ON ÷ OFF")}
          series={repeats}
          xDomain={[0.5, Math.max(1.5, (repeats[0]?.x.length ?? 1) + 0.5)]}
          xTitle={t("重复", "repeat")}
          xDigits={0}
          yDigits={1}
          refs={[{ y: PUBLISHED.low, y2: PUBLISHED.high, label: t(`公布 ${PUBLISHED.low}–${PUBLISHED.high}×（别的 GPU）`, `published ${PUBLISHED.low}–${PUBLISHED.high}×, other GPUs`) }]}
          xLabel={(x) => t(`第 ${fixed(x, 0)} 次重复`, `repeat ${fixed(x, 0)}`)}
          idle={isNum(run?.speedup) ? t(`合并 ${times(run.speedup)}`, `pooled ${times(run.speedup)}`) : ""}
          empty={t("没有逐次重复的加速比", "no per-repeat speedups")}
        />
        <MiniBars
          title={t("力误差，相对 RMSE", "force error, relative RMSE")}
          bars={bars}
          note={reference?.description ? t(`相对参考：${reference.description}`, `against the reference: ${reference.description}`) : undefined}
          quotes={reference?.description ? [reference.description] : undefined}
          noteShort={t("相对收敛的参考（悬停标题看它的设定）", "against a converged reference (set-up: hover the title)")}
          empty={item.system.accuracy?.reference_error ? t(`参考计算未完成：${item.system.accuracy.reference_error}`, `the reference did not complete: ${item.system.accuracy.reference_error}`) : t("这个体系没有收敛参考", "no converged reference for this system")}
        />
      </div>
    </StageFrame>
  );
}
