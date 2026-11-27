/**
 * THE RACE: demo1's two trajectories of the same kinase in two linked 3D views, OFF (stock OpenMM)
 * and ON (cuPotential), one camera. One GPU wall clock runs for both; each view plays the frames
 * its engine really produced and advances its simulation clock at its own measured rate, towards
 * a finish line at the length of the trajectory.
 *
 * Under the views: the two lanes with the finish line, the residue strip with the C-alpha RMSF of
 * each arm, the transport bar, and three charts that follow the two playheads: C-alpha RMSD,
 * C-alpha RMSF per residue (hover: the residue lights up in both views) and one thermodynamic
 * observable. Every picture is a pure function of the playback position, so pause, scrub and the
 * reduced-motion start at the finish show exactly what playing shows.
 */
import { Flag } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { useLang } from "@/i18n";
import { setPointOf } from "@/lib/derive";
import { duration, fixed, int, isNum, nsPerDay, signed, simLength } from "@/lib/format";
import { usePlayback } from "@/lib/playback";
import type { ArmKey, MeanSem, StructuresBlock } from "@/lib/types";
import type { MolStructure, MolViewHandle } from "@/mol/api";
import { blendFrame, frameIndexAt } from "@/mol/frames";
import type { Trajectory } from "@/mol/frames";
import { MolView } from "@/mol/MolView";
import { ARM_COLOR } from "@/mol/palette";
import { polymerResidues, writePdb } from "@/mol/pdb";
import { useSecondaryStructure } from "@/mol/useSecondaryStructure";

import { MiniChart } from "./charts";
import type { MiniChartHandle, MiniSeries } from "./charts";
import { ARM_NAME, numberingOf, pocketInFileNumbers } from "./model";
import type { TrajectoryItem } from "./model";
import { gpuSeconds, lapseLabel, raceModel, raceSentence, simulatedPs } from "./race";
import type { RaceArm } from "./race";
import { ResidueStrip, displayNumber } from "./ResidueStrip";
import type { StripRow } from "./ResidueStrip";
import { ArmLegend, StageFrame, Transport, baseViewState, playerKey } from "./stage";
import type { StageCommon } from "./stage";
import { ArmChip, Segmented } from "./ui";

type Observable = "temperature_k" | "density_g_ml" | "potential_kj_mol";

const OBSERVABLES: Record<Observable, { zh: string; en: string; short: string; unit: string; digits: number; sigma: "temperature_diff_sigma" | "density_diff_sigma" | "potential_diff_sigma" }> = {
  temperature_k: { zh: "温度，K", en: "temperature, K", short: "T", unit: "K", digits: 2, sigma: "temperature_diff_sigma" },
  density_g_ml: { zh: "密度，g/mL", en: "density, g/mL", short: "ρ", unit: "g/mL", digits: 4, sigma: "density_diff_sigma" },
  potential_kj_mol: { zh: "势能，kJ/mol", en: "potential energy, kJ/mol", short: "U", unit: "kJ/mol", digits: 0, sigma: "potential_diff_sigma" },
};

const armColor = (key: ArmKey) => (key === "off" ? "var(--off)" : "var(--on)");

export function RaceStage({ item, trajectory, structures: structureBlock, theme, display, onApi, onCapabilities, onUses, onSpinEnd, onInspector, autoplay, bare = false, playerName = "wb-race" }: StageCommon & { item: TrajectoryItem; trajectory: Trajectory | null; structures?: StructuresBlock | null; autoplay: boolean }) {
  const { t, lang } = useLang();
  const demo1 = item.demo1;
  const race = useMemo(() => raceModel(demo1), [demo1]);
  // in the workbench the race keeps its position while another selection is on show and starts by itself only once per page load
  const player = usePlayback(race?.duration ?? 1, { name: playerName, autoplay: autoplay && race !== null, remember: !bare, deferred: true });
  const handles = useRef<Partial<Record<ArmKey, MolViewHandle | null>>>({});
  const shown = useRef<Partial<Record<ArmKey, boolean>>>({});
  const unlink = useRef<(() => void)[]>([]);
  const [hover, setHover] = useState<string | null>(null);
  const [phase, setPhase] = useState<0 | 1 | 2>(0);
  const [observable, setObservable] = useState<Observable>("temperature_k");
  const clockRef = useRef<HTMLSpanElement>(null);
  const psRefs = useRef<Partial<Record<ArmKey, HTMLSpanElement | null>>>({});
  const shareRefs = useRef<Partial<Record<ArmKey, HTMLSpanElement | null>>>({});
  const laneRefs = useRef<Partial<Record<ArmKey, HTMLDivElement | null>>>({});
  const laneText = useRef<Partial<Record<ArmKey, HTMLSpanElement | null>>>({});
  const doneRefs = useRef<Partial<Record<ArmKey, HTMLDivElement | null>>>({});
  const rmsdChart = useRef<MiniChartHandle>(null);
  const obsChart = useRef<MiniChartHandle>(null);
  const scratch = useRef<Float32Array | null>(null);

  const residues = useMemo(() => (trajectory ? polymerResidues(trajectory.parsed) : []), [trajectory]);
  const ss = useSecondaryStructure(trajectory?.pdb, residues);
  // the same kinase is numbered from the start of the prepared file here and by the crystal structure in the binding site: the data links the two
  const numbering = useMemo(() => numberingOf(structureBlock, item.systemId), [structureBlock, item.systemId]);
  const pocket = useMemo(() => {
    const keys = new Set(residues.map((r) => r.key));
    return pocketInFileNumbers(structureBlock, numbering).filter((key) => keys.has(key));
  }, [structureBlock, numbering, residues]);
  const oneChain = new Set(residues.map((r) => r.chain)).size <= 1;
  /** where a residue stands on the x axis of the RMSF chart: its display number in a one-chain protein, its position along the chains otherwise */
  const residueX = useCallback((index: number) => (oneChain && residues[index] ? displayNumber(residues[index], numbering) : index + 1), [oneChain, residues, numbering]);
  const termini = useMemo(() => {
    const out: { key: string; text: string }[] = [];
    residues.forEach((residue, i) => {
      if (i === 0 || residues[i - 1].chain !== residue.chain) out.push({ key: residue.key, text: oneChain ? "N" : `N·${residue.chain}` });
      if (i === residues.length - 1 || residues[i + 1].chain !== residue.chain) out.push({ key: residue.key, text: oneChain ? "C" : `C·${residue.chain}` });
    });
    return out;
  }, [residues, oneChain]);

  const rmsfRange = useMemo(() => {
    const all = (["off", "on"] as const).flatMap((key) => trajectory?.arms[key]?.rmsfCa ?? []).filter(isNum);
    return all.length ? { min: Math.min(...all), max: Math.max(...all) } : null;
  }, [trajectory]);

  const structures = useMemo(() => {
    const out: Partial<Record<ArmKey, MolStructure>> = {};
    if (!trajectory) return out;
    for (const key of ["off", "on"] as const) {
      const arm = trajectory.arms[key];
      if (!arm) continue;
      const values: Record<string, number> = {};
      trajectory.residueKeys.forEach((residue, i) => {
        if (isNum(arm.rmsfCa[i])) values[residue] = arm.rmsfCa[i];
      });
      out[key] = {
        id: `race:${key}`,
        title: `${item.target} ${ARM_NAME[key].label}`,
        pdb: trajectory.pdb,
        frames: arm.frames,
        residueProperty: rmsfRange ? { label: "Cα RMSF", unit: "Å", values, min: rmsfRange.min, max: rmsfRange.max } : undefined,
      };
    }
    return out;
  }, [trajectory, item.target, rmsfRange]);

  useEffect(() => {
    onUses({ structure: Boolean(trajectory), pocket: false, property: Boolean(rmsfRange), chains: !oneChain, labels: true });
  }, [onUses, trajectory, rmsfRange, oneChain]);

  // the race starts by itself once, when its views are on screen and have had a moment to finish their shaders; without frames, at once
  useEffect(() => {
    if (trajectory) return;
    const timer = window.setTimeout(() => player.autostart(), 300);
    return () => window.clearTimeout(timer);
  }, [trajectory, player]);

  /** Where an arm is at viewing time `time`: simulated ps and the fractional index into its stored frames. */
  const positionOf = useCallback(
    (arm: RaceArm, time: number) => {
      if (!race) return { ps: 0, frame: 0 };
      const ps = simulatedPs(race, arm, gpuSeconds(race, time));
      const times = trajectory?.arms[arm.key]?.timesPs;
      return { ps, frame: times ? frameIndexAt(times, ps) : 0 };
    },
    [race, trajectory],
  );

  // the frame loop: everything on screen follows the playback position
  useEffect(() => {
    if (!race) return;
    return player.onFrame((time) => {
      const gpu = gpuSeconds(race, time);
      if (clockRef.current) clockRef.current.textContent = fixed(gpu, 2);
      const reveal: Record<string, number> = {};
      for (const arm of race.arms) {
        const { ps, frame } = positionOf(arm, time);
        const share = ps / race.lengthPs;
        reveal[arm.key] = ps;
        if (shown.current[arm.key]) handles.current[arm.key]?.setFrame(frame);
        const psNode = psRefs.current[arm.key];
        if (psNode) psNode.textContent = fixed(ps, 1);
        const shareNode = shareRefs.current[arm.key];
        if (shareNode) shareNode.textContent = `${Math.floor(share * 100 + 1e-9)} %`;
        const lane = laneRefs.current[arm.key];
        if (lane) lane.style.transform = `scaleX(${share})`;
        const text = laneText.current[arm.key];
        if (text) text.textContent = share >= 1 ? `${duration(arm.seconds)} GPU` : `${fixed(ps, 0)} ps`;
        const done = doneRefs.current[arm.key];
        if (done) done.style.opacity = share >= 1 ? "1" : "0";
      }
      rmsdChart.current?.reveal(reveal);
      obsChart.current?.reveal(reveal);
      const next = gpu >= race.last.seconds - 1e-9 ? 2 : gpu >= race.first.seconds - 1e-9 ? 1 : 0;
      setPhase((current) => (current === next ? current : next));
    });
  }, [player, race, positionOf, observable]);

  // one camera for both views: whatever the user does to one is copied to the other
  const link = useCallback(() => {
    for (const off of unlink.current) off();
    unlink.current = [];
    const [a, b] = [handles.current.off, handles.current.on];
    if (!a || !b) return;
    unlink.current.push(a.onCameraChange((camera) => b.setCamera(camera)));
    unlink.current.push(b.onCameraChange((camera) => a.setCamera(camera)));
  }, []);
  useEffect(() => () => unlink.current.forEach((off) => off()), []);

  const onHandle = useCallback(
    (key: ArmKey) => (handle: MolViewHandle | null) => {
      handles.current[key] = handle;
      if (!handle) shown.current[key] = false;
      link();
      const first = handles.current.off ?? handles.current.on;
      onCapabilities(first?.capabilities ?? null);
    },
    [link, onCapabilities],
  );
  const onShown = useCallback(
    (key: ArmKey) => () => {
      shown.current[key] = true;
      // the second view takes the camera of the first, then both show their arm's current frame
      const other = handles.current[key === "off" ? "on" : "off"];
      const own = handles.current[key];
      if (own && other && shown.current[key === "off" ? "on" : "off"]) own.setCamera(other.getCamera());
      player.seek(player.now());
      const arms = race?.arms.length ?? 1;
      if (Object.values(shown.current).filter(Boolean).length >= arms) window.setTimeout(() => player.autostart(), 600);
    },
    [player, race],
  );

  useEffect(() => {
    onApi({
      png: async () => {
        const out: { name: string; dataUrl: string }[] = [];
        for (const key of ["off", "on"] as const) {
          const handle = handles.current[key];
          const arm = race?.arms.find((entry) => entry.key === key);
          const ps = race && arm ? positionOf(arm, player.now()).ps : null;
          if (handle && shown.current[key]) out.push({ name: `race_${key}_view.png`, dataUrl: await handle.toPng(2, `${item.target} · ${key.toUpperCase()}${ps !== null ? ` · ${fixed(ps, 1)} ps` : ""}`) });
        }
        return out;
      },
      pdb: () => {
        if (!trajectory || !race) return [];
        const out: { name: string; text: string }[] = [];
        for (const arm of race.arms) {
          const frames = trajectory.arms[arm.key]?.frames;
          if (!frames) continue;
          const { ps, frame } = positionOf(arm, player.now());
          scratch.current ??= new Float32Array(trajectory.nAtoms * 3);
          const coords = blendFrame(frames, frame, scratch.current);
          out.push({ name: `race_${arm.key}_${fixed(ps, 0)}ps.pdb`, text: writePdb(trajectory.parsed, coords, `${item.target} ${arm.label} at ${fixed(ps, 1)} ps (${trajectory.selection}; superposed on the first stored frame)`) });
        }
        return out;
      },
      resetView: () => {
        const first = handles.current.off ?? handles.current.on;
        first?.focus({ all: true }, 300);
        window.setTimeout(() => {
          const [a, b] = [handles.current.off, handles.current.on];
          if (a && b) b.setCamera(a.getCamera());
        }, 340);
      },
      key: race ? playerKey(player, race.duration / 100) : undefined,
      toggle: player.toggle,
      restart: player.restart,
    });
    return () => onApi(null);
  }, [onApi, trajectory, race, player, positionOf, item.target]);

  if (!race) {
    return (
      <StageFrame overline={t("轨迹", "Trajectory")} title={item.target} sentence={t("demo1 的结果里没有速率或轨迹长度，所以没有可以比赛的轨迹。", "demo1's result holds no rate or trajectory length, so there is no trajectory to race.")} onInspector={onInspector}>
        <div className="wb-view" />
      </StageFrame>
    );
  }

  const flaggedArms = race.arms.filter((arm) => arm.disturbed === true || arm.disturbed === null);
  const sentence = raceSentence(race, phase);
  const lapse = lapseLabel(race, phase >= 1 ? race.firstAt + 1 : 0, player.speed);
  const pick = (text: { zh: string; en: string }) => (lang === "zh" ? text.zh : text.en);

  // ---- charts ----
  const rmsdSeries: MiniSeries[] = race.arms.flatMap((arm) => {
    const data = trajectory?.arms[arm.key];
    return data ? [{ key: arm.key, label: arm.label, color: armColor(arm.key), x: data.timesPs, y: data.rmsdCa }] : [];
  });
  const rmsfSeries: MiniSeries[] = race.arms.flatMap((arm) => {
    const data = trajectory?.arms[arm.key];
    return data ? [{ key: arm.key, label: arm.label, color: armColor(arm.key), x: data.rmsfCa.map((_, i) => residueX(i)), y: data.rmsfCa }] : [];
  });
  /** the residue a position on the x axis of the RMSF chart belongs to */
  const residueAt = (x: number) => {
    let best = -1;
    for (let i = 0; i < residues.length; i++) if (best < 0 || Math.abs(residueX(i) - x) < Math.abs(residueX(best) - x)) best = i;
    return best >= 0 ? residues[best] : null;
  };
  const obs = OBSERVABLES[observable];
  const obsSeries: MiniSeries[] = race.arms.flatMap((arm) => {
    const series = demo1.series?.[arm.key];
    const x = (series?.time_ps ?? []).filter(isNum);
    return x.length > 1 ? [{ key: arm.key, label: arm.label, color: armColor(arm.key), x, y: (series?.[observable] ?? []) as (number | null)[] }] : [];
  });
  const stat = (key: ArmKey): MeanSem | undefined => demo1.results?.[key]?.[observable];
  const sigma = (demo1.comparison as Record<string, unknown> | undefined)?.[obs.sigma];
  // the read-out of the third chart, the fullest text first: means with their standard errors and the difference in σ, then without the errors, then the means alone (a narrow chart shows the first that fits its two lines; the errors stand in the inspector as well)
  const nb = " ";
  const means = (errors: boolean) => race.arms.map((arm) => `${arm.label}${nb}${fixed(stat(arm.key)?.mean, obs.digits)}${errors ? `${nb}±${nb}${fixed(stat(arm.key)?.sem_block ?? stat(arm.key)?.sem_naive, obs.digits)}` : ""}`).join(" · ");
  const delta = isNum(sigma) ? ` · Δ${nb}${signed(sigma, 1)}${nb}σ` : "";
  const obsIdle = [`${means(true)}${delta}`, `${means(false)}${delta}`, means(false)];
  // the set point of the thermostat, when one can be had: a reference line in the temperature chart; where the number comes from is said in the tooltip of the chart's title and in the inspector
  const setPoint = setPointOf(demo1);
  const analysis = trajectory ? (Object.values(trajectory.arms).every((arm) => arm?.analysis === "data") ? "data" : "page") : null;

  const rows: StripRow[] = rmsfRange
    ? race.arms.flatMap((arm) => {
        const data = trajectory?.arms[arm.key];
        return data ? [{ key: arm.key, label: `RMSF ${arm.label}`, unit: "Å", values: data.rmsfCa, min: rmsfRange.min, max: rmsfRange.max }] : [];
      })
    : [];

  return (
    <StageFrame
      overline={t(`轨迹 · ${demo1.ensemble ? demo1.ensemble.toUpperCase() : "MD"}${isNum(item.atoms) ? ` · ${int(item.atoms)} 个原子` : ""}`, `Trajectory · ${demo1.ensemble ? demo1.ensemble.toUpperCase() : "MD"}${isNum(item.atoms) ? ` · ${int(item.atoms)} atoms` : ""}`)}
      title={`${item.target} ${simLength(race.lengthPs)}: OFF vs ON`}
      sentence={pick(sentence)}
      flagged={flaggedArms.length > 0}
      bare={bare}
      onInspector={onInspector}
    >
      <div className={`wb-view ${race.arms.length > 1 ? "wb-view-split" : ""}`}>
        {race.arms.map((arm) => {
          const structure = structures[arm.key] ?? null;
          const state = { ...baseViewState(theme, display, "uniform", ARM_COLOR[theme][arm.key]), highlight: hover, labels: display.labels ? termini : [] };
          return (
            <div key={arm.key} className="wb-view-cell" data-arm={arm.key}>
              {structure ? (
                <MolView
                  structure={structure}
                  state={state}
                  onHandle={onHandle(arm.key)}
                  onShown={onShown(arm.key)}
                  onSpinEnd={onSpinEnd}
                  onHover={(hit) => setHover(hit && !hit.hetero ? hit.key : null)}
                  showChain={!oneChain}
                  displayResid={numbering ? (hit) => displayNumber(hit, numbering) : undefined}
                  label={t(`${arm.label} 路径的轨迹：${item.target} 的蛋白`, `The trajectory of the ${arm.label} arm: the protein of ${item.target}`)}
                />
              ) : (
                <div className="wb-view-empty">
                  <span className="label">{t("没有帧", "no frames")}</span>
                  <p className="mt-2 max-w-[40ch] text-[12.5px] leading-snug text-ink-2">
                    {t("结果里没有这条路径的轨迹帧（或没有原子名，画不出蛋白）。时钟和计数仍按实测速率走。", "The result set holds no frames for this arm (or no atom names to draw a protein from). The clocks and counters still follow the measured rate.")}
                  </p>
                </div>
              )}
              <div className="hud hud-tl">
                <div className="flex items-center gap-2">
                  <ArmChip arm={arm.key} className="!h-2.5 !w-2.5" />
                  <span className="hud-name">
                    {arm.label} · {pick(ARM_NAME[arm.key].name)}
                  </span>
                </div>
              </div>
              <div className="hud hud-tr text-right">
                <div className="hud-rate">
                  {nsPerDay(arm.nsPerDay)} <span className="hud-unit">ns/day</span>
                </div>
                <div className="hud-sub">{arm.source === "p50" ? t("各报告区间的中位数", "median of the report intervals") : t("整段运行，含输出", "whole run, reporting included")}</div>
                {isNum(arm.low) && isNum(arm.high) && (
                  <div className="hud-sub !mt-0">
                    p05–p95 {nsPerDay(arm.low)}–{nsPerDay(arm.high)}
                  </div>
                )}
                {arm.disturbed === true && <div className="hud-flag">{t("带标记：运行前后 GPU 被别的任务占用", "flagged: another job used the GPU around the run")}</div>}
                {arm.disturbed === null && <div className="hud-flag">{t("带标记：GPU 空闲检查没能运行", "flagged: the quiet-GPU check could not run")}</div>}
              </div>
              <div className="hud hud-bl">
                <div className="flex items-baseline gap-2">
                  <span ref={(node) => void (psRefs.current[arm.key] = node)} className="hud-big">
                    0.0
                  </span>
                  <span className="hud-unit">ps</span>
                </div>
                <div className="hud-sub">
                  <span ref={(node) => void (shareRefs.current[arm.key] = node)} className="text-ink">
                    0 %
                  </span>{" "}
                  {t(`，共 ${simLength(race.lengthPs)}`, `of ${simLength(race.lengthPs)}`)}
                </div>
              </div>
              <div ref={(node) => void (doneRefs.current[arm.key] = node)} className="hud hud-br text-right" style={{ opacity: 0 }}>
                <div className="hud-finished" style={{ borderColor: armColor(arm.key) }}>
                  <Flag size={11} strokeWidth={2.4} aria-hidden /> {t("完成", "finished")}
                </div>
                <div className="hud-sub">
                  {duration(arm.seconds)} {t("GPU 时间", "of GPU time")}
                </div>
              </div>
            </div>
          );
        })}
      </div>
      <div className="wb-lanes" role="img" aria-label={t(`两条跑道：终点线在 ${simLength(race.lengthPs)}`, `Two lanes: the finish line is at ${simLength(race.lengthPs)}`)}>
        <div className="wb-lane wb-lane-head">
          <span />
          <span className="wb-lane-finish">
            {t("终点线", "finish line")} · {simLength(race.lengthPs)} <Flag size={10} strokeWidth={2.4} aria-hidden />
          </span>
          <span>{t("已模拟的时间", "simulated time")}</span>
        </div>
        {race.arms.map((arm) => (
          <div key={arm.key} className="wb-lane">
            <span className="wb-lane-label">{arm.label}</span>
            <div className="wb-lane-track">
              <div ref={(node) => void (laneRefs.current[arm.key] = node)} className="wb-lane-fill" style={{ background: armColor(arm.key) }} />
            </div>
            <span ref={(node) => void (laneText.current[arm.key] = node)} className="wb-lane-text num" />
          </div>
        ))}
      </div>
      {!bare && residues.length > 0 && (
        <ResidueStrip
          byChainPosition={display.color === "index"}
          byChain={display.color === "chain"}
          residues={residues}
          ss={ss}
          theme={theme}
          rows={rows}
          numbering={numbering}
          marked={pocket}
          markedLabel={pocket.length ? t("口袋", "pocket") : undefined}
          active={hover}
          onHover={setHover}
          onPick={(key) => (handles.current.off ?? handles.current.on)?.focus({ residues: [key] }, 300)}
        />
      )}
      <Transport player={player} what={t("比赛", "the race")} format={(time) => `${fixed(time, 1)} / ${fixed(race.duration, 1)} s`} onKey={(event) => playerKey(player, race.duration / 100)(event)}>
        <div className="wb-clock">
          <span className="label wb-hide-narrow">{t("GPU 时钟", "GPU wall clock")}</span>
          <span className="label wb-show-narrow">GPU</span>
          <span ref={clockRef} className="wb-clock-value num">
            0.00
          </span>
          <span className="text-[11px] text-ink-3">s</span>
        </div>
        <div className="wb-lapse">
          <span className="text-ink">{pick(lapse.factor)}</span>
          <span className="wb-hide-narrow text-ink-3"> · {pick(lapse.note)}</span>
        </div>
      </Transport>
      {!bare && (
      <>
      <ArmLegend>
        <span className="text-ink-3" title={analysis === "data" ? (trajectory?.analysisMethod ?? undefined) : undefined}>
          {trajectory
            ? analysis === "data"
              ? t("RMSD / RMSF：Cα，由收集脚本从保存的帧算出", "RMSD / RMSF: C-alpha, computed by the collector from the stored frames")
              : t("RMSD / RMSF：Cα，对第一帧做最小二乘叠合后由本页计算", "RMSD / RMSF: C-alpha, computed by this page after a least-squares fit to the first stored frame")
            : ""}
        </span>
        <span className="ml-auto">
          <Segmented label={t("第三张图的观测量", "Observable of the third chart")} value={observable} choices={(Object.keys(OBSERVABLES) as Observable[]).map((key) => ({ value: key, label: OBSERVABLES[key].short, title: lang === "zh" ? OBSERVABLES[key].zh : OBSERVABLES[key].en }))} onChange={setObservable} />
        </span>
      </ArmLegend>
      <div className="wb-charts">
        <MiniChart ref={rmsdChart} title={t("Cα RMSD（相对第一帧），Å", "C-alpha RMSD to the first frame, Å")} series={rmsdSeries} xDomain={[0, race.lengthPs]} fromZero xTitle="ps" xLabel={(x) => `t = ${fixed(x, 0)} ps`} empty={t("没有轨迹帧", "no frames in this result set")} />
        <MiniChart
          title={t("每个残基的 Cα RMSF，Å", "C-alpha RMSF per residue, Å")}
          series={rmsfSeries}
          xDomain={[residueX(0), Math.max(residueX(0) + 1, residueX(residues.length - 1))]}
          fromZero
          xTitle={t("残基", "res.")}
          xDigits={0}
          xTick={(x) => String(Math.round(x))}
          xLabel={(x) => {
            const residue = residueAt(x);
            return residue ? `${oneChain ? "" : `${residue.chain}:`}${residue.resname} ${displayNumber(residue, numbering)}` : fixed(x, 0);
          }}
          onHoverX={(x) => setHover(x === null ? null : (residueAt(x)?.key ?? null))}
          idle={`${numbering && oneChain ? t(`横轴：${numbering.target} 编号`, `x: ${numbering.target} numbering`) : oneChain ? t("横轴：制备文件里的序号", "x: number in the prepared file") : t("横轴：沿链的位置", "x: position along the chains")} · ${t("悬停：在两个视图中高亮", "hover marks the residue")}`}
          empty={t("没有轨迹帧", "no frames in this result set")}
        />
        <MiniChart
          key={observable}
          ref={obsChart}
          title={lang === "zh" ? obs.zh : obs.en}
          series={obsSeries}
          xDomain={[0, race.lengthPs]}
          xTitle="ps"
          yDigits={obs.digits > 2 ? 3 : obs.digits === 0 ? 0 : 1}
          xLabel={(x) => `t = ${fixed(x, 0)} ps`}
          hint={observable === "temperature_k" && setPoint ? pick(setPoint.full) : undefined}
          refs={observable === "temperature_k" && setPoint ? [{ y: setPoint.kelvin, label: pick(setPoint.label) }] : []}
          idle={obsIdle}
          empty={t("没有时间序列（demo1 的 CSV 缺失）", "no time series (demo1's CSV files are missing)")}
        />
      </div>
      </>
      )}
    </StageFrame>
  );
}
