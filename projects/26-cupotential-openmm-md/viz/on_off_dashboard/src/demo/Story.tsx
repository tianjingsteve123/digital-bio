/**
 * STORY: the presenter mode of the workbench, one component the application mounts.
 *
 *   <Story data={data} frames={frames} theme={theme} slots={{ race: <RaceStage />, site: <SiteStage /> }} onClose={...} />
 *
 * Seven scenes, each ONE sentence computed from the data (lib/verdict.ts) over the picture that
 * shows it: (1) the race on the kinase; (2) the physics check: temperature, density, RMSD, RMSF; (3) the
 * benchmark set: lanes, scaling, the published range; (4) accuracy against the converged
 * reference; (5) the binding site and the alchemical morph beside the edge card; (6) time to
 * solution; (7) method, provenance, caveats.
 *
 * THE STAGE. Every scene is laid out on one design canvas, STAGE_WIDTH wide and between
 * STAGE_HEIGHT and STAGE_HEIGHT_MAX high (16:9 to 16:10), and the whole canvas is magnified
 * uniformly to the box the story fills. A scene therefore looks the same on a 1440 x 900 projector
 * and a 1920 x 1080 wall: nothing reflows, nothing scrolls.
 *
 * THE SLOTS. Scenes 1 and 5 show the workbench's own 3D stages (`slots.race`, `slots.site`:
 * src/workbench/StorySlots.tsx). A WebGL view must not be magnified by a CSS transform (it would
 * be drawn at the canvas size and blurred, and its picking would be off), so a slot node is NOT
 * rendered on the stage: the scene leaves an empty box, and the node is mounted in a layer above
 * the stage, in real pixels, exactly over that box (StorySlot). A slot without a node (the data
 * holds no trajectory, or no FEP edge) says which result is missing and how to produce it.
 *
 * KEYS. Right / left arrow step the scenes; Page Down / Page Up do so always, whatever has the
 * focus (a clicker sends those). 1 to 7 jump to a scene, Home / End to the first / last. The space
 * bar plays and pauses the scene, R restarts it, T switches the theme, L the language (their
 * buttons are in the application's bar, which a full-screen scene covers), F full screen, Escape
 * leaves. Only a real slider keeps the arrow keys for itself. After a click on a
 * button or a chart the focus returns to the story, so the keys keep working. A 3D view in a slot
 * takes the focus when it is clicked or dragged, but it leaves the arrow keys to the scenes (the
 * slot says so with data-mol-arrows="host"; a view is turned with the mouse there).
 *
 * FULL SCREEN covers the application's bar and footer, so a full-screen scene carries what they
 * say itself: the sample banner and the notices above, and under the scene one line with the
 * licence note, the provenance of the data and the count of flagged runs.
 */
import { ArrowLeft, ArrowRight, Maximize2, Minimize2, X } from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent as ReactMouseEvent, ReactNode } from "react";

import { Figure, TipRow, TipTitle } from "@/components/chart/Figure";
import { LineChart } from "@/components/chart/LineChart";
import { pick, useLang } from "@/i18n";
import { autoplayAllowed } from "@/lib/address";
import { ARMS, isSimulated, measuredEnsembles, setPointOf } from "@/lib/derive";
import { fixed, isNum, signed } from "@/lib/format";
import { decodeFrames } from "@/lib/frames";
import type { DecodedFrames } from "@/lib/frames";
import { LICENCE_NOTE, provenanceWords } from "@/lib/provenance";
import { pageNotices } from "@/lib/quality";
import { nearestIndex } from "@/lib/scale";
import { structureSeries } from "@/lib/structure";
import type { StructureSeries } from "@/lib/structure";
import type { Dashboard, Ensemble, MdValidationBlock, StructuresBlock } from "@/lib/types";
import { cn } from "@/lib/utils";
import { accuracyVerdict, bindingVerdict, flaggedRunsWords, methodFinding, physicsVerdict, raceFinding, setFinding, timeVerdict } from "@/lib/verdict";
import type { Finding } from "@/lib/verdict";
import { ReferenceFigure, SinglePoint } from "@/sections/Agreement";
import { EdgeCard } from "@/sections/FepBinding";
import { TimeExplorer } from "@/sections/FepTime";
import { Boundary, Empty, FindingLine, FlagTag } from "@/sections/kit";
import { MethodDigest } from "@/sections/Method";
import { RmsdFigure, RmsfFigure } from "@/sections/Physics";
import { ScalingFigure } from "@/sections/Throughput";
import { numberingOf } from "@/workbench/model";
import { Lanes } from "./Lanes";

/** The design canvas of a scene, in its own pixels. */
export const STAGE_WIDTH = 1080;
export const STAGE_HEIGHT = 608;
export const STAGE_HEIGHT_MAX = 675;

interface Scene {
  id: "race" | "physics" | "set" | "accuracy" | "binding" | "time" | "method";
  zh: string;
  en: string;
  /** the anchor of the report section that holds the evidence, and its number */
  evidence: [string, string];
  /** name of the scene's own player in window.__cupo, when it has one */
  player?: string;
  /** the slot the application fills with a 3D stage of the workbench, which brings its own player */
  slot?: "race" | "site";
}

export const SCENES: Scene[] = [
  { id: "race", zh: "激酶上的赛跑", en: "The race on the kinase", evidence: ["physics", "05"], slot: "race" },
  { id: "physics", zh: "物理一致性检验", en: "The physics check", evidence: ["physics", "05"] },
  { id: "set", zh: "FEP+ 基准集", en: "The FEP+ benchmark set", evidence: ["throughput", "02"], player: "story.lanes" },
  { id: "accuracy", zh: "对收敛参考的精度", en: "Accuracy against the reference", evidence: ["agreement", "04"] },
  { id: "binding", zh: "结合位点与炼金变换", en: "Binding site and morph", evidence: ["binding", "06"], slot: "site" },
  { id: "time", zh: "求解时间", en: "Time to solution", evidence: ["time", "08"] },
  { id: "method", zh: "方法、出处与边界", en: "Method, provenance, caveats", evidence: ["method", "09"] },
];

/** The scene a "?scene=" value asks for: a 1-based number, or the first scene for anything else. */
export function sceneFromParam(value: string | null): number {
  const number = Number(value);
  return Number.isInteger(number) && number >= 1 && number <= SCENES.length ? number - 1 : 0;
}

export interface StoryProps {
  data: Dashboard;
  /** the frames of demo1, when the application has decoded them already (else they are decoded here) */
  frames?: DecodedFrames | null;
  theme: "dark" | "light";
  /** switches the theme (the T key and a button); without it the story offers neither */
  onTheme?: () => void;
  /** the scene on show (0-based) and its setter; the story keeps its own when they are not given */
  scene?: number;
  onScene?: (scene: number) => void;
  /** leaves the story (Escape and a button); without it the story offers neither */
  onClose?: () => void;
  /** true: cover the viewport; false (default): fill the positioned parent */
  overlay?: boolean;
  /** the 3D views of the application for the two scenes that have a slot; each is mounted only while its scene is on */
  slots?: { race?: ReactNode; site?: ReactNode };
  /** the space bar ("toggle") or R ("restart") was pressed in a scene whose slot the application fills */
  onSlotKey?: (slot: "race" | "site", key: "toggle" | "restart") => void;
  /** "evidence in the report": the application switches to the report and scrolls to this section; without it the link is not shown */
  onEvidence?: (section: string) => void;
}

interface Fit {
  scale: number;
  height: number;
  left: number;
  top: number;
}

/** How the canvas sits in a box: magnified as far as both directions allow, centred, a little taller in a 16:10 box. */
function fitStage(width: number, height: number): Fit {
  const scale = Math.max(0.1, Math.min(width / STAGE_WIDTH, height / STAGE_HEIGHT));
  const stage = Math.floor(Math.min(STAGE_HEIGHT_MAX, height / scale));
  return { scale, height: stage, left: (width - STAGE_WIDTH * scale) / 2, top: Math.max(0, (height - stage * scale) / 2) };
}

/** What only a control itself can use: text fields, selects and real sliders keep their keys. */
const TYPING = "input:not([type='range']), select, textarea, [contenteditable='true'], [role='listbox'], [role='combobox']";
const SLIDER = "input[type='range'], [role='slider']";

interface SlotRect {
  left: number;
  top: number;
  width: number;
  height: number;
}

/**
 * A slot of a scene. With a node from the application the stage keeps an empty box, whose place on
 * screen is reported through `onRect` (the story mounts the node there, unmagnified); without one
 * the children (what is missing, in words) are drawn on the stage.
 */
function StorySlot({ name, filled, onRect, children }: { name: "race" | "site"; filled: boolean; onRect: (rect: SlotRect | null) => void; children: ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const element = ref.current;
    const root = element?.closest<HTMLElement>(".rp-story");
    if (!filled || !element || !root) {
      onRect(null);
      return;
    }
    const measure = () => {
      const [box, frame] = [element.getBoundingClientRect(), root.getBoundingClientRect()];
      onRect({ left: box.left - frame.left, top: box.top - frame.top, width: box.width, height: box.height });
    };
    measure();
    // the scene slides in over 0.4 s and the stage is refitted when the box of the story changes: measure after both
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    observer.observe(root);
    const timers = [window.setTimeout(measure, 60), window.setTimeout(measure, 450)];
    return () => {
      observer.disconnect();
      timers.forEach((timer) => window.clearTimeout(timer));
      onRect(null);
    };
  }, [filled, onRect]);
  return (
    <div ref={ref} className="h-full min-h-0" data-story-slot={name} data-filled={filled}>
      {filled ? null : children}
    </div>
  );
}

/** Temperature or density of both trajectories over time, with the difference of the means in the subtitle: one quarter of the physics scene. */
function TraceFigure({ demo1, column }: { demo1: MdValidationBlock; column: "temperature_k" | "density_g_ml" }) {
  const { t, lang } = useLang();
  const series = demo1.series ?? {};
  const arms = ARMS.filter((arm) => (series[arm.key]?.time_ps?.length ?? 0) > 1);
  const temperature = column === "temperature_k";
  // the thermostat's set point as a line in the temperature panel, with where the number comes from: the two arms are not only read against each other
  const setPoint = temperature ? setPointOf(demo1) : null;
  const [unit, digits] = temperature ? ["K", 2] : ["g/mL", 4];
  const cmp = demo1.comparison;
  const [difference, sigma] = temperature ? [cmp?.temperature_diff_k, cmp?.temperature_diff_sigma] : [cmp?.density_diff_g_ml, cmp?.density_diff_sigma];
  const title = temperature ? t("温度", "Temperature") : t("密度", "Density");
  if (!arms.length) return <Empty what={t("demo1 的时间序列缺失。", "The time series of demo1 are missing.")} />;
  return (
    <Figure
      title={title}
      subtitle={
        <>
          {unit} {t("对模拟时间（ps）；后半段均值", "against simulated time (ps); second-half means")}, ON − OFF = <span className="num text-ink">{isNum(difference) ? `${signed(difference, digits)} ${unit}` : "n/a"}</span>
          {isNum(sigma) && (
            <>
              {" = "}
              <span className="num font-semibold text-ink">{fixed(Math.abs(sigma), 1)} σ</span> {t("（块平均标准误）", "(block standard errors)")}
            </>
          )}
          {setPoint && (
            <span data-set-point={setPoint.borrowed ? "demo2" : "demo1"} title={pick(setPoint.full, lang)}>
              {t("；细线：", "; thin line: ")}
              {pick(setPoint.label, lang)}
              {setPoint.borrowed ? t("（demo2 的记录）", " (demo2's record)") : ""}
            </span>
          )}
        </>
      }
      table={{
        head: [t("时间，ps", "Time, ps"), ...arms.map((arm) => `${arm.label}, ${unit}`)],
        rows: (series[arms[0].key]?.time_ps ?? []).map((time, i) => [fixed(time, 0), ...arms.map((arm) => fixed(series[arm.key]?.[column]?.[i], digits))]),
      }}
      fill
    >
      {(width, room) => (
        <LineChart
          width={width}
          height={room}
          series={arms.map((arm) => ({ key: arm.key, label: arm.label, color: arm.color, x: series[arm.key]?.time_ps ?? [], y: series[arm.key]?.[column] ?? [], endLabel: arm.label }))}
          xTitle={t("模拟时间，ps", "simulated time, ps")}
          yTitle={`${title}, ${unit}`}
          yFormat={(v) => fixed(v, temperature ? 0 : 3)}
          refLines={setPoint ? [{ y: setPoint.kelvin }] : undefined}
          tight
          ariaLabel={t(`两条轨迹的${title}随时间的变化`, `${title} of both trajectories over time`)}
          renderTip={(x) => (
            <>
              <TipTitle>t = {fixed(x, 0)} ps</TipTitle>
              {arms.map((arm) => (
                <TipRow key={arm.key} color={arm.color} value={`${fixed(series[arm.key]?.[column]?.[nearestIndex(series[arm.key]?.time_ps ?? [], x)], digits)} ${unit}`} label={arm.label} />
              ))}
            </>
          )}
        />
      )}
    </Figure>
  );
}

/** Scene 2: temperature, density, C-alpha RMSD and C-alpha RMSF of both arms, four small figures. */
function PhysicsScene({ demo1, structure, structures }: { demo1: MdValidationBlock | null | undefined; structure: StructureSeries | null; structures?: StructuresBlock | null }) {
  const { t } = useLang();
  // the same numbering as the workbench and the report: that of the binding site when the data links the two
  const numbering = numberingOf(structures, typeof demo1?.settings?.system_spec === "string" ? demo1.settings.system_spec : null);
  if (!demo1) return <Empty what={t("结果目录里没有 demo1 的结果。", "No demo1 result in the results directory.")} command="bash in_env.sh python demo1_simple_md.py" />;
  const missing = <Empty what={t("没有可用于结构分析的帧（RMSD、RMSF 需要 demo1_frames.json）。", "No frames for the structural checks (RMSD and RMSF need demo1_frames.json).")} />;
  return (
    <div className="grid h-full min-h-0 grid-cols-2 grid-rows-2 gap-3">
      <TraceFigure demo1={demo1} column="temperature_k" />
      {structure ? <RmsdFigure structure={structure} fill /> : missing}
      <TraceFigure demo1={demo1} column="density_g_ml" />
      {structure ? <RmsfFigure structure={structure} fill numbering={numbering} /> : missing}
    </div>
  );
}

export function Story({ data, frames, theme, onTheme, scene: sceneProp, onScene, onClose, overlay = false, slots, onSlotKey, onEvidence }: StoryProps) {
  const { t, lang, setLang } = useLang();
  const rootRef = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState<Fit>(() => fitStage(window.innerWidth, window.innerHeight));
  const [fullscreen, setFullscreen] = useState(false);
  const [ownScene, setOwnScene] = useState(0);
  const index = Math.max(0, Math.min(SCENES.length - 1, sceneProp ?? ownScene));
  const setScene = onScene ?? setOwnScene;
  const current = SCENES[index];
  const [slotRect, setSlotRect] = useState<SlotRect | null>(null);

  const decoded = useMemo(() => (frames === undefined ? decodeFrames(data.frames) : frames), [frames, data.frames]);
  const structure = useMemo(() => structureSeries(data.frames, decoded), [data.frames, decoded]);
  const measured = measuredEnsembles(data.md);
  const ensemble: Ensemble = measured.includes("npt") ? "npt" : (measured[0] ?? "npt");
  const notices = pageNotices(data).filter((notice) => notice.kind !== "info");
  const banner = data.source !== "measured" ? "sample" : isSimulated(data) ? "simulated" : null;
  const flagged = flaggedRunsWords(data.md);

  // the canvas follows the box the story fills
  useLayoutEffect(() => {
    const root = rootRef.current;
    if (!root) return;
    const update = () => setFit(fitStage(root.clientWidth, root.clientHeight));
    update();
    const observer = new ResizeObserver(update);
    observer.observe(root);
    const onFullscreen = () => setFullscreen(document.fullscreenElement !== null);
    document.addEventListener("fullscreenchange", onFullscreen);
    return () => {
      observer.disconnect();
      document.removeEventListener("fullscreenchange", onFullscreen);
    };
  }, []);

  // every scene starts with the keys on the story itself
  useEffect(() => {
    rootRef.current?.focus({ preventScroll: true });
  }, [index]);

  const toggleFullscreen = useCallback(() => {
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => {});
    else void rootRef.current?.requestFullscreen?.().catch(() => {});
  }, []);

  const slotNode = current.slot ? slots?.[current.slot] : undefined;
  const slotFilled = slotNode !== undefined && slotNode !== null;

  useEffect(() => {
    const step = (by: number) => setScene(Math.max(0, Math.min(SCENES.length - 1, index + by)));
    const inside = (target: EventTarget | null) => !rootRef.current || !(target instanceof Node) || rootRef.current.contains(target) || target === document.body || target === document.documentElement;
    // Page Down / Page Up belong to the scenes whatever has the focus, a slider included: taken before any control sees them
    const onPaging = (event: KeyboardEvent) => {
      if (event.altKey || event.ctrlKey || event.metaKey || (event.key !== "PageDown" && event.key !== "PageUp")) return;
      if ((event.target as HTMLElement | null)?.closest?.(TYPING)) return;
      event.preventDefault();
      event.stopPropagation();
      step(event.key === "PageDown" ? 1 : -1);
    };
    const onKey = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || !inside(event.target)) return;
      const target = event.target as HTMLElement | null;
      const typing = Boolean(target?.closest?.(TYPING));
      const slider = Boolean(target?.closest?.(SLIDER));
      // a chart that was reached with the Tab key reads its values with the arrow keys; a click on it gives the keys back (see refocus)
      const chart = Boolean(target?.closest?.("svg[tabindex]"));
      const remote = !slotFilled && current.player ? window.__cupo?.[current.player] : undefined;
      const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
      const playable = Boolean(remote) || (slotFilled && onSlotKey !== undefined);
      if (key === "Escape") {
        if (!onClose || target?.closest?.("[role='listbox']")) return;
        event.preventDefault();
        onClose();
      } else if (typing) {
        return;
      } else if ((key === "ArrowRight" || key === "ArrowLeft") && !slider && !chart) {
        event.preventDefault();
        step(key === "ArrowRight" ? 1 : -1);
      } else if ((key === "Home" || key === "End") && !slider) {
        event.preventDefault();
        setScene(key === "Home" ? 0 : SCENES.length - 1);
      } else if (/^[1-9]$/.test(key) && Number(key) <= SCENES.length) {
        event.preventDefault();
        setScene(Number(key) - 1);
      } else if (key === " " && playable && !target?.closest?.("button, a[href], summary")) {
        event.preventDefault();
        if (remote) remote.toggle();
        else if (current.slot) onSlotKey?.(current.slot, "toggle");
      } else if (key === "r" && playable) {
        event.preventDefault();
        if (remote) {
          remote.seek(0);
          remote.play();
        } else if (current.slot) onSlotKey?.(current.slot, "restart");
      } else if (key === "t" && onTheme) {
        event.preventDefault();
        onTheme();
      } else if (key === "l") {
        event.preventDefault();
        setLang(lang === "zh" ? "en" : "zh");
      } else if (key === "f") {
        event.preventDefault();
        toggleFullscreen();
      }
    };
    window.addEventListener("keydown", onPaging, true);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onPaging, true);
      window.removeEventListener("keydown", onKey);
    };
  }, [index, current.player, current.slot, slotFilled, setScene, onClose, onTheme, onSlotKey, toggleFullscreen, lang, setLang]);

  /**
   * After a click with the pointer the focus goes back to the story, unless the click went to
   * something that needs the focus to work (a slider, a text field) or into a view of the
   * application. A button that was clicked would otherwise keep the space bar and the arrow keys
   * to itself. A "click" made with the keyboard (detail 0) leaves the focus where it is.
   */
  const refocus = (event: ReactMouseEvent<HTMLDivElement>) => {
    if (event.detail === 0) return;
    const target = event.target as HTMLElement;
    if (target.closest(`${TYPING}, ${SLIDER}, .rp-slot-layer`)) return;
    window.setTimeout(() => rootRef.current?.focus({ preventScroll: true }), 0);
  };

  const finding: Finding = useMemo(() => {
    switch (current.id) {
      case "race":
        return raceFinding(data.md_validation);
      case "physics":
        return physicsVerdict(data.md_validation, structure).finding;
      case "set":
        return setFinding(data, ensemble);
      case "accuracy":
        return accuracyVerdict(data.md).finding;
      case "binding":
        return bindingVerdict(data).finding;
      case "time":
        return timeVerdict(data).finding;
      default:
        return methodFinding(data);
    }
  }, [current.id, data, structure, ensemble]);
  const sentence = pick(finding.text, lang);
  // Chinese needs fewer characters for the same sentence: the size steps are counted in the width it takes
  const weight = lang === "zh" ? sentence.length * 1.75 : sentence.length;
  const title = lang === "zh" ? current.zh : current.en;
  const playable = slotFilled ? onSlotKey !== undefined : Boolean(current.player);
  const kbd = "num border border-rule bg-surface px-1.5 py-0.5 text-ink-2";
  const onSlotRect = useCallback((rect: SlotRect | null) => setSlotRect(rect), []);

  return (
    <div
      ref={rootRef}
      className="rp rp-story outline-none"
      data-dark={theme === "dark"}
      data-overlay={overlay}
      lang={lang === "zh" ? "zh-CN" : "en"}
      role="region"
      aria-roledescription={t("演示", "presentation")}
      aria-label={t(`第 ${index + 1} 幕，共 ${SCENES.length} 幕：${title}`, `Scene ${index + 1} of ${SCENES.length}: ${title}`)}
      tabIndex={-1}
      onClick={refocus}
    >
        <div className="rp-stage" style={{ width: STAGE_WIDTH, height: fit.height, transform: `translate(${fit.left}px, ${fit.top}px) scale(${fit.scale})` }}>
          {/* the banner and the notices are the application's, above; a full-screen scene covers them, so it carries them itself */}
          {banner && fullscreen && (
            <div role="alert" className="shrink-0 px-6 py-1 text-[11.5px] font-semibold leading-snug" style={{ background: "var(--warn)", color: "#14181a" }}>
              {banner === "sample"
                ? t("样例数据，不是测量结果：每个数字、每个原子都是合成的（scripts/make_sample.py）。", "SAMPLE DATA, NOT A MEASUREMENT. Every number and every atom is synthetic (scripts/make_sample.py).")
                : t("模拟运行：加速比没有意义。ON 路径是套着插件名字的原版 OpenMM（--simulate）。", "SIMULATED RUN: THE SPEEDUPS MEAN NOTHING. The ON arm is stock OpenMM behind the plugin's names (--simulate).")}
            </div>
          )}
          <header className="flex shrink-0 items-center gap-x-3 border-b border-rule bg-surface px-6 py-1.5">
            {/* the name, the language and the theme are in the application's bar above; this strip is the scenes only */}
            <nav aria-label={t("各幕", "Scenes")} className="btn-group flex min-w-0">
              {SCENES.map((item, i) => (
                <button key={item.id} type="button" className="btn h-7 px-2" aria-pressed={i === index} aria-label={t(`第 ${i + 1} 幕：${item.zh}`, `Scene ${i + 1}: ${item.en}`)} onClick={() => setScene(i)}>
                  <span className="num">{i + 1}</span>
                  {i === index && <span className="normal-case tracking-normal">{title}</span>}
                </button>
              ))}
            </nav>
            {fullscreen &&
              notices.slice(0, 2).map((notice) => (
              <span key={notice.id} title={pick(notice.text, lang)} className="min-w-0 shrink">
                <FlagTag severity={notice.kind === "crit" ? "crit" : "warn"}>{pick(notice.head, lang)}</FlagTag>
              </span>
            ))}
            <span className="flex-1" />
            <div className="btn-group flex shrink-0">
              <button type="button" className="btn h-7 px-2" onClick={toggleFullscreen} aria-label={fullscreen ? t("退出全屏 (F)", "Leave full screen (F)") : t("全屏 (F)", "Enter full screen (F)")} title="F">
                {fullscreen ? <Minimize2 size={13} aria-hidden /> : <Maximize2 size={13} aria-hidden />}
              </button>
            </div>
            <div className="btn-group flex shrink-0">
              <button type="button" className="btn h-7 px-2" onClick={() => setScene(Math.max(0, index - 1))} disabled={index === 0} aria-label={t("上一幕（左方向键）", "Previous scene (left arrow)")}>
                <ArrowLeft size={14} aria-hidden />
              </button>
              <button type="button" className="btn h-7 px-2" onClick={() => setScene(Math.min(SCENES.length - 1, index + 1))} disabled={index === SCENES.length - 1} aria-label={t("下一幕（右方向键）", "Next scene (right arrow)")}>
                <ArrowRight size={14} aria-hidden />
              </button>
            </div>
            {onClose && (
              <button type="button" className="btn h-7 shrink-0 px-2" onClick={onClose} aria-label={t("离开演示 (Esc)", "Leave the story (Escape)")}>
                <X size={14} aria-hidden />
                Esc
              </button>
            )}
          </header>
          <div key={current.id} className={cn("flex min-h-0 flex-1 flex-col px-6 pb-2 pt-3", !slotFilled && "scene-enter")}>
            <div className="grid shrink-0 grid-cols-[minmax(0,4fr)_minmax(0,8fr)] items-end gap-x-8 pb-3">
              <div className="min-w-0">
                <span className="label">
                  {t(`第 ${String(index + 1).padStart(2, "0")} 幕 / ${String(SCENES.length).padStart(2, "0")}`, `Scene ${String(index + 1).padStart(2, "0")} of ${String(SCENES.length).padStart(2, "0")}`)}
                </span>
                <h2 className={cn("display mt-2 uppercase leading-[1] text-ink", title.length > 22 ? "text-[20px]" : "text-[25px]")}>{title}</h2>
              </div>
              <FindingLine finding={finding} className={cn("border-l-2 border-ink pl-4", weight > 400 ? "text-[12.5px]" : weight > 300 ? "text-[13.5px]" : weight > 215 ? "text-[14.5px]" : "text-[16.5px]")} />
            </div>
            <div className="min-h-0 min-w-0 flex-1" data-stage-body>
              <Boundary name={current.en}>
                {current.id === "race" && (
                  <div className="panel registered h-full">
                    <StorySlot name="race" filled={slotFilled} onRect={onSlotRect}>
                      <Empty what={t("结果目录里没有 demo1 的结果，所以没有可以比赛的轨迹。", "No demo1 result in the results directory, so there is no trajectory to race.")} command="bash in_env.sh python demo1_simple_md.py" />
                    </StorySlot>
                  </div>
                )}
                {current.id === "physics" && <PhysicsScene demo1={data.md_validation} structure={structure} structures={data.structures} />}
                {current.id === "set" && (
                  <div className="grid h-full grid-cols-[minmax(0,7fr)_minmax(0,5fr)] gap-4">
                    <div className="panel registered min-h-0">
                      <Lanes md={data.md} ensemble={ensemble} name="story.lanes" autoplay={autoplayAllowed()} />
                    </div>
                    <ScalingFigure md={data.md} ensemble={ensemble} fill />
                  </div>
                )}
                {current.id === "accuracy" && (
                  <div className="grid h-full grid-cols-2 gap-4">
                    <SinglePoint md={data.md} forcesOnly fill />
                    <ReferenceFigure md={data.md} forcesOnly fill />
                  </div>
                )}
                {current.id === "binding" && (
                  <div className="grid h-full grid-cols-[minmax(0,58fr)_minmax(0,42fr)] gap-4">
                    <div className="panel registered min-h-0">
                      <StorySlot name="site" filled={slotFilled} onRect={onSlotRect}>
                        <Empty what={t("结果目录里没有 demo3 的结果，所以没有可以显示的结合口袋和配体。", "No demo3 result in the results directory, so there is no binding site and no ligand to show.")} command="bash in_env.sh python demo3_fep_on_off.py" />
                      </StorySlot>
                    </div>
                    <EdgeCard data={data} compact className="panel min-h-0 overflow-hidden" />
                  </div>
                )}
                {current.id === "time" && (
                  <div className="panel registered h-full">
                    <TimeExplorer data={data} fill />
                  </div>
                )}
                {current.id === "method" && <MethodDigest data={data} />}
              </Boundary>
            </div>
            <footer className="mt-2 flex shrink-0 items-center justify-between gap-x-6 border-t border-rule pt-1.5 text-[11px] text-ink-3">
              <span className="whitespace-nowrap">
                <kbd className={kbd}>←</kbd> <kbd className={kbd}>→</kbd> {t("换幕", "scenes")}
                {playable && (
                  <>
                    {" · "}
                    <kbd className={kbd}>{t("空格", "space")}</kbd> {t("播放 / 暂停", "play / pause")}
                  </>
                )}
                {" · "}
                <kbd className={kbd}>L</kbd> {t("语言", "language")}
                {onTheme && (
                  <>
                    {" · "}
                    <kbd className={kbd}>T</kbd> {t("主题", "theme")}
                  </>
                )}
                {" · "}
                <kbd className={kbd}>F</kbd> {t("全屏", "full screen")}
                {onClose && (
                  <>
                    {" · "}
                    <kbd className={kbd}>Esc</kbd> {t("离开", "leave")}
                  </>
                )}
              </span>
              {onEvidence && (
                <button type="button" onClick={() => onEvidence(current.evidence[0])} className="whitespace-nowrap text-ink-2 underline decoration-rule underline-offset-2 hover:text-ink hover:decoration-ink">
                  {t(`证据在报告的第 ${current.evidence[1]} 节`, `evidence: section ${current.evidence[1]} of the report`)}
                </button>
              )}
            </footer>
            {/* in full screen the application's footer is out of sight: its licence note, the provenance and the flag count stand here */}
            {fullscreen && (
              <div className="mt-1 flex shrink-0 items-baseline gap-x-4 text-[11px] leading-snug text-ink-3" data-story-footer>
                <span className="min-w-0 flex-1">{pick(LICENCE_NOTE, lang)}</span>
                <span className="shrink-0 whitespace-nowrap">
                  {provenanceWords(data, lang, banner === "simulated")}
                  {flagged ? ` · ${pick(flagged, lang)}` : ""}
                </span>
              </div>
            )}
          </div>
        </div>
      {/* the application's 3D view of this scene: above the stage, in real pixels, exactly over the slot the scene leaves */}
      {slotFilled && slotRect && (
        <div className="rp-slot-layer" style={{ left: slotRect.left, top: slotRect.top, width: slotRect.width, height: slotRect.height }} data-story-slot-layer={current.slot} data-mol-arrows="host">
          {slotNode}
        </div>
      )}
    </div>
  );
}
