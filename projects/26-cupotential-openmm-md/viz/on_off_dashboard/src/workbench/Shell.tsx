/**
 * The application shell: the bar at the top (name, maturity badge, run stamp, the three modes,
 * language, theme), what the page must say before any number (sample data, a simulated run, an
 * unfinished run), the mode on show, and the one line at the bottom of every mode: the licence
 * note and the provenance of what is on screen (where the data came from, when it was measured,
 * when the page was built, what draws the 3D views).
 *
 * The WORKBENCH is this folder's own. STORY and REPORT live in src/demo and src/sections and
 * arrive as render props from src/App.tsx, each inside its own error boundary.
 *
 * Address parameters: ?mode=workbench|story|report, ?theme=dark|light, ?lang=zh|en,
 * ?sel=<system>|trajectory|edge|edge:solvent, ?scene=<n> (opens the story at scene n), and the
 * fragment #<section> for the report. The page writes them back as the reader moves (the mode
 * here, the selection, the scene and the section where they change), so a reload returns to the
 * same view and its address can be sent.
 */
import { AlertTriangle, FlaskConical, Moon, Sun } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";
import { setAddress } from "@/lib/address";
import { pauseAllPlayers } from "@/lib/playback";
import { LICENCE_NOTE, provenanceWords } from "@/lib/provenance";
import { pageNotices } from "@/lib/quality";
import { ENGINE_LABEL } from "@/mol/engine";
import type { ThemeName } from "@/mol/palette";
import type { Dashboard } from "@/lib/types";

import { useStorySlots } from "./StorySlots";
import type { StorySlots } from "./StorySlots";
import { dataKind, flagSummary } from "./notices";
import { Workbench } from "./Workbench";

export type Mode = "workbench" | "story" | "report";

export interface StorySlot {
  theme: ThemeName;
  onTheme: () => void;
  onClose: () => void;
  /** the scene the address asked for (?scene=3 or ?present=3), else null */
  scene: string | null;
  /** the workbench's 3D views for the scenes of the story that have a slot for one */
  slots: StorySlots["slots"];
  onSlotKey: StorySlots["onSlotKey"];
  /** switch to the report and scroll to the section with this anchor */
  onEvidence: (section: string) => void;
}

export interface ReportSlot {
  theme: ThemeName;
}

const THEME_KEY = "cupo-workbench-theme";

function initialTheme(): ThemeName {
  const fromUrl = new URLSearchParams(window.location.search).get("theme");
  if (fromUrl === "light" || fromUrl === "dark") return fromUrl;
  try {
    const stored = window.localStorage.getItem(THEME_KEY);
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // storage can be unavailable on file:// pages: the default is used
  }
  // the molecular workspace is the hero of the page: dark unless the reader chose otherwise
  return "dark";
}

function initialMode(): Mode {
  const params = new URLSearchParams(window.location.search);
  const mode = params.get("mode");
  if (mode === "story" || mode === "report" || mode === "workbench") return mode;
  return params.get("present") !== null || params.get("scene") !== null ? "story" : "workbench";
}

/** "RTX 5000 Ada Laptop GPU" from "NVIDIA RTX 5000 Ada Generation Laptop GPU": the name as it fits a bar. */
function shortGpu(name: string | undefined): string | null {
  if (!name) return null;
  return name.replace(/^NVIDIA\s+/i, "").replace(/\s+Generation\b/i, "");
}

export function Shell({ data, story, report }: { data: Dashboard; story?: (slot: StorySlot) => ReactNode; report?: (slot: ReportSlot) => ReactNode }) {
  const { t, lang, setLang } = useLang();
  const [theme, setTheme] = useState<ThemeName>(initialTheme);
  const [mode, setMode] = useState<Mode>(initialMode);
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const lastMode = useRef<Mode>("workbench");

  useEffect(() => {
    const wanted = params.get("lang");
    if (wanted === "zh" || wanted === "en") setLang(wanted);
  }, [params, setLang]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(THEME_KEY, theme);
    } catch {
      // see initialTheme
    }
  }, [theme]);

  // the workbench never scrolls the page; the report does. The address names the mode on show.
  useEffect(() => {
    document.documentElement.dataset.mode = mode;
    // the workbench writes its selection, the story its scene and the report its section themselves; a mode that is left takes its own parameter with it
    setAddress({ mode, ...(mode === "workbench" ? { scene: null } : mode === "story" ? { sel: null } : { sel: null, scene: null }) }, mode === "report" ? undefined : "");
  }, [mode]);

  const toggleTheme = useCallback(() => setTheme((current) => (current === "dark" ? "light" : "dark")), []);
  const storySlots = useStorySlots(data, theme);
  /** the report section the story asked to see: scrolled to once the report is on screen */
  const [evidence, setEvidence] = useState<string | null>(null);
  const [openNotices, setOpenNotices] = useState<string[]>([]);
  useEffect(() => {
    if (mode !== "report" || !evidence) return;
    const timer = window.setTimeout(() => {
      document.querySelector(`.app-report #${CSS.escape(evidence)}`)?.scrollIntoView({ block: "start" });
      setEvidence(null);
    }, 80);
    return () => window.clearTimeout(timer);
  }, [mode, evidence]);
  const go = useCallback(
    (next: Mode) => {
      if (next === mode) return;
      // the players of the mode that is left stop before another mode starts its own
      pauseAllPlayers();
      if (mode !== "story") lastMode.current = mode;
      setMode(next);
    },
    [mode],
  );

  const closeStory = useCallback(() => go(lastMode.current === "story" ? "workbench" : lastMode.current), [go]);
  const showEvidence = useCallback(
    (section: string) => {
      setEvidence(section);
      go("report");
    },
    [go],
  );

  const env = data.environment ?? data.md?.environment ?? data.md_validation?.environment;
  const kind = dataKind(data);
  const notices = pageNotices(data);
  const flags = flagSummary(data);
  const stamp = [shortGpu(env?.gpu?.name), env?.gpu?.driver ? t(`驱动 ${env.gpu.driver}`, `driver ${env.gpu.driver}`) : null, env?.date?.slice(0, 10)].filter(Boolean).join(" · ");
  // where what is on screen comes from, in the order a reader asks: which data, measured when (the span of the recorded runs), built when, drawn by what
  const provenance = `${provenanceWords(data, lang, kind === "simulated")} · 3D: ${ENGINE_LABEL}`;
  const modes: { id: Mode; label: string; available: boolean; why: string }[] = [
    { id: "workbench", label: t("工作台", "Workbench"), available: true, why: "" },
    { id: "story", label: t("演示", "Story"), available: Boolean(story), why: t("这个页面没有装入演示模式", "the story is not part of this page") },
    { id: "report", label: t("报告", "Report"), available: Boolean(report), why: t("这个页面没有装入报告", "the report is not part of this page") },
  ];

  return (
    <div className="app" data-mode={mode}>
      {kind && (
        <div role="alert" className="app-banner">
          {kind === "sample"
            ? t("样例数据，不是测量结果：这个页面上的每个数字、每个原子都是合成的（scripts/make_sample.py），只用来展示页面的功能。", "SAMPLE DATA, NOT A MEASUREMENT: every number and every atom on this page is synthetic (scripts/make_sample.py) and only shows what the page does.")
            : t("模拟运行：ON 路径其实是套着插件名字的原版 OpenMM（--simulate），加速比没有意义。", "SIMULATED RUN: the ON arm is stock OpenMM behind the plugin's names (--simulate), so the speedups mean nothing.")}
        </div>
      )}
      <header className="top-bar app-bar">
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); go("workbench"); }} aria-label={t("cuPotential 工作台：回到工作台", "cuPotential Workbench: back to the workbench")}>
          <span className="brand-mark" aria-hidden>
            <span className="bg-off" />
            <span className="bg-on" />
          </span>
          <span className="brand-name">
            cuPotential <span className="brand-name-2">Workbench</span>
          </span>
        </a>
        <span className="maturity" title={t("cuPotential 是早期试用版软件；一次运行的每个数字都只对跑它的那块 GPU 成立。", "cuPotential is early-access software; every number of a run holds only for the GPU that run was made on.")}>
          <FlaskConical size={11} strokeWidth={2.4} aria-hidden />
          {t("早期试用版", "early access")}
          <span className="maturity-more"> · {t("一块 GPU", "one GPU")}</span>
        </span>
        {stamp && (
          <span className="run-stamp num" title={t("这次运行：GPU、驱动、测量日期", "This run: GPU, driver, date of the measurement")}>
            {stamp}
          </span>
        )}
        <span className="flex-1" />
        {flags && flags.flagged > 0 && (
          <span className="flag-tag h-7 shrink-0" title={t(`MD 基准的 ${flags.runs} 次测量里有 ${flags.flagged} 次带数据质量标记（共 ${flags.flags} 条）；每个数字旁边都能看到它的标记。`, `${flags.flagged} of the ${flags.runs} runs of the MD benchmark carry a data-quality flag (${flags.flags} flags in all); every number shows its flags where it is printed.`)}>
            <AlertTriangle size={12} strokeWidth={2.6} aria-hidden />
            <span>
              {flags.flagged}/{flags.runs} {t("次带标记", "runs flagged")}
            </span>
          </span>
        )}
        <nav className="mode-tabs" aria-label={t("模式", "Modes")}>
          {modes.map((entry) => (
            <button key={entry.id} type="button" className="mode-tab" aria-current={mode === entry.id ? "page" : undefined} disabled={!entry.available} title={entry.available ? undefined : entry.why} onClick={() => go(entry.id)}>
              {entry.label}
            </button>
          ))}
        </nav>
        <div className="seg" role="group" aria-label={t("语言", "Language")}>
          <button type="button" className="seg-item" aria-pressed={lang === "zh"} onClick={() => setLang("zh")} lang="zh-CN">
            中文
          </button>
          <button type="button" className="seg-item" aria-pressed={lang === "en"} onClick={() => setLang("en")} lang="en">
            EN
          </button>
        </div>
        <button type="button" className="btn btn-icon" onClick={toggleTheme} aria-label={theme === "dark" ? t("切换到浅色主题", "Switch to the light theme") : t("切换到深色主题", "Switch to the dark theme")}>
          {theme === "dark" ? <Sun size={13} aria-hidden /> : <Moon size={13} aria-hidden />}
        </button>
      </header>
      {notices.length > 0 && (
        <div role="status" className="app-notices">
          {notices.map((notice) => {
            const text = lang === "zh" ? notice.text.zh : notice.text.en;
            // a critical notice is always whole. The others fold to one line where the workbench is short of height
            // (index.css); a click, Enter or the tooltip gives the whole text, and the head is never cut
            const folds = notice.kind !== "crit";
            const open = openNotices.includes(notice.id);
            const toggle = () => setOpenNotices((ids) => (ids.includes(notice.id) ? ids.filter((id) => id !== notice.id) : [...ids, notice.id]));
            return (
              <div
                key={notice.id}
                className={`notice notice-${notice.kind}`}
                data-notice={notice.id}
                data-open={folds ? open : undefined}
                title={folds ? text : undefined}
                tabIndex={folds ? 0 : undefined}
                onClick={folds ? toggle : undefined}
                onKeyDown={folds ? (event) => { if (event.key === "Enter") toggle(); } : undefined}
              >
                <strong className="font-mono text-[11px] font-semibold uppercase tracking-[0.07em]">{lang === "zh" ? notice.head.zh : notice.head.en}</strong>
                <span className="min-w-0 flex-1">{text}</span>
              </div>
            );
          })}
        </div>
      )}

      {/* one mode at a time: the 3D views of the workbench are released while another mode is on, and it comes back with the same selection */}
      {mode === "workbench" && <Workbench data={data} theme={theme} active />}
      {mode === "report" && (
        <div className="app-report" data-page-root>
          {report?.({ theme })}
        </div>
      )}
      {mode === "story" && (
        <div className="app-story">
          {story?.({
            theme,
            onTheme: toggleTheme,
            onClose: closeStory,
            scene: params.get("scene") ?? params.get("present"),
            slots: storySlots.slots,
            onSlotKey: storySlots.onSlotKey,
            onEvidence: showEvidence,
          })}
        </div>
      )}

      {/* on paper only, in the two modes that are things to use: the report is the printable form */}
      <p className="print-note">
        {t(
          "工作台和演示是交互视图，不能打印。请切换到“报告”模式再打印（报告里有“打印”按钮）：那里有同样的数字，九节，每张图都有表格。",
          "The workbench and the story are interactive views and do not print. Switch to the Report mode and print from there (it has a Print button): the same numbers in nine sections, every chart with its table.",
        )}
      </p>

      <footer className="app-status">
        <span className="min-w-0 truncate" title={lang === "zh" ? LICENCE_NOTE.zh : LICENCE_NOTE.en}>
          {lang === "zh" ? LICENCE_NOTE.zh : LICENCE_NOTE.en}
        </span>
        <span className="flex-1" />
        <span className="shrink-0" data-provenance>
          {provenance}
        </span>
      </footer>
    </div>
  );
}
