/**
 * REPORT: the scrolling benchmark report of the workbench, one component the application mounts.
 *
 *   <Report data={data} frames={frames} />
 *
 * Nine sections, every number computed from the data object: verdict; MD throughput in its two
 * groups; scaling, efficiency and GPU behaviour; agreement and accuracy; same physics; the binding
 * free energy of the FEP edge; the legs one by one; time to solution; method and provenance. Every
 * chart has a table view, the page prints as a light sheet, and headings, verdict sentences and
 * chart titles follow the language of the page (useLang).
 *
 * The component scrolls with whatever scrolls around it (the page, or the mode area of the
 * application): its section strip sticks to the top of that scroller, and links between sections
 * scroll it without touching the address of the page. It keeps its own choice of ensemble and FEP
 * leg unless the application passes them in.
 */
import { Printer } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { MouseEvent } from "react";

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useLang } from "@/i18n";
import { addressHash, setAddress } from "@/lib/address";
import { ENSEMBLES, isSimulated, legsOf, measuredEnsembles, olderBlocks, pickLeg } from "@/lib/derive";
import { decodeFrames } from "@/lib/frames";
import type { DecodedFrames } from "@/lib/frames";
import { allFlags } from "@/lib/quality";
import { flaggedRunsWords } from "@/lib/verdict";
import { structureSeries } from "@/lib/structure";
import type { Dashboard, Ensemble } from "@/lib/types";
import { Agreement } from "./Agreement";
import { FepLegs } from "./Fep";
import { Binding } from "./FepBinding";
import { TimeToSolution } from "./FepTime";
import { ScalingAndGpu } from "./GpuBehaviour";
import { Boundary, FlagTag, useDark } from "./kit";
import { Method } from "./Method";
import { Physics } from "./Physics";
import { Throughput } from "./Throughput";
import { Verdict } from "./Verdict";

/** The sections of the report: anchor, number, title in both languages. */
export const REPORT_SECTIONS = [
  ["verdict", "01", "结论", "Verdict"],
  ["throughput", "02", "吞吐量", "Throughput"],
  ["scaling", "03", "规模与 GPU", "Scaling & GPU"],
  ["agreement", "04", "精度", "Accuracy"],
  ["physics", "05", "同样的物理", "Same physics"],
  ["binding", "06", "结合自由能", "Binding ΔΔG"],
  ["fep", "07", "FEP 各支", "FEP legs"],
  ["time", "08", "求解时间", "Time to solution"],
  ["method", "09", "方法", "Method"],
] as const;

export interface ReportProps {
  data: Dashboard;
  /** the frames of demo1, when the application has decoded them already (else they are decoded here) */
  frames?: DecodedFrames | null;
  /** the ensemble on show and its setter; the report keeps its own when they are not given */
  ensemble?: Ensemble;
  onEnsemble?: (ensemble: Ensemble) => void;
  /** the FEP leg on show in section 07 and its setter; the report keeps its own when they are not given */
  leg?: string | null;
  onLeg?: (leg: string) => void;
  /** the theme of the page; without it the report reads the page background token and follows it */
  theme?: "dark" | "light";
}

export function Report({ data, frames, ensemble: ensembleProp, onEnsemble, leg: legProp, onLeg, theme }: ReportProps) {
  const { t, lang } = useLang();
  const dark = useDark(theme);
  const rootRef = useRef<HTMLDivElement>(null);
  const measured = measuredEnsembles(data.md);
  const [ownEnsemble, setOwnEnsemble] = useState<Ensemble>(measured.includes("npt") ? "npt" : (measured[0] ?? "npt"));
  const ensemble = ensembleProp ?? ownEnsemble;
  const setEnsemble = onEnsemble ?? setOwnEnsemble;
  const legs = useMemo(() => legsOf(data), [data]);
  const [ownLeg, setOwnLeg] = useState<string | null>(null);
  const leg = pickLeg(legs, legProp ?? ownLeg);
  const setLeg = onLeg ?? setOwnLeg;
  const decoded = useMemo(() => (frames === undefined ? decodeFrames(data.frames) : frames), [frames, data.frames]);
  const structure = useMemo(() => structureSeries(data.frames, decoded), [data.frames, decoded]);
  const [active, setActive] = useState<string>("verdict");
  /** a section a link has just been clicked for: it is the current one until the scroll that takes the reader there has ended */
  const clicked = useRef<{ id: string; until: number } | null>(null);

  /*
   * The section on show, for the strip: the LAST section whose top is at or above the line a
   * clicked section lands on (its scroll margin, a little below the sticky strip). Asking which
   * section crosses a band near the top would name the section before the one that was clicked,
   * because that one still reaches into the band.
   */
  useEffect(() => {
    const root = rootRef.current;
    const scroller = root?.closest<HTMLElement>(".app-report") ?? null;
    if (!root) return;
    const sections = Array.from(root.querySelectorAll<HTMLElement>("[data-report-section]"));
    const LANDING = 120;
    let frame = 0;
    const update = () => {
      frame = 0;
      const now = performance.now();
      if (clicked.current && now < clicked.current.until) return;
      clicked.current = null;
      const top = (scroller ?? document.documentElement).getBoundingClientRect().top;
      let current = sections[0]?.id;
      for (const section of sections) if (section.getBoundingClientRect().top - Math.max(0, top) <= LANDING) current = section.id;
      // at the very end of the report the last section is the one on show, however short it is
      if (scroller && scroller.scrollTop + scroller.clientHeight >= scroller.scrollHeight - 2) current = sections[sections.length - 1]?.id;
      if (current) setActive(current);
    };
    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };
    const target: HTMLElement | Window = scroller ?? window;
    target.addEventListener("scroll", onScroll, { passive: true });
    update();
    return () => {
      target.removeEventListener("scroll", onScroll);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, []);

  // the address names the section on show, and a report opened with a section in its address goes there
  useEffect(() => {
    setAddress({ mode: "report" }, active === "verdict" ? "" : active);
  }, [active]);
  useEffect(() => {
    const wanted = addressHash();
    const target = wanted ? rootRef.current?.querySelector<HTMLElement>(`#${CSS.escape(wanted)}`) : null;
    if (!wanted || !target) return;
    clicked.current = { id: wanted, until: performance.now() + 600 };
    setActive(wanted);
    target.scrollIntoView({ block: "start", behavior: "instant" });
  }, []);

  // a short block is kept on one sheet, a tall one may break (report.css): which is which is measured when a print begins
  useEffect(() => {
    const mark = () => {
      for (const element of rootRef.current?.querySelectorAll<HTMLElement>("figure, .panel") ?? []) element.classList.toggle("print-keep", element.offsetHeight < 460);
    };
    window.addEventListener("beforeprint", mark);
    return () => window.removeEventListener("beforeprint", mark);
  }, []);

  // Print button: the report is laid out for the sheet before the dialog opens, so every chart is measured at the printed width
  const print = () => {
    const root = document.documentElement;
    root.classList.add("printing");
    window.dispatchEvent(new Event("resize"));
    const done = () => {
      root.classList.remove("printing");
      window.dispatchEvent(new Event("resize"));
      window.removeEventListener("afterprint", done);
    };
    window.addEventListener("afterprint", done);
    // two frames: one for the layout at the printed width, one for the charts that were measured in it
    window.requestAnimationFrame(() => window.requestAnimationFrame(() => window.setTimeout(() => window.print(), 60)));
  };

  // a link to a section scrolls to it; the address of the page (which the application may use) is left alone
  const onLink = (event: MouseEvent<HTMLDivElement>) => {
    const anchor = (event.target as HTMLElement).closest<HTMLAnchorElement>("a[href^='#']");
    const id = anchor?.getAttribute("href")?.slice(1);
    const target = id ? rootRef.current?.querySelector<HTMLElement>(`#${CSS.escape(id)}`) : null;
    if (!anchor || !target) return;
    event.preventDefault();
    // the clicked section is the current one at once, and stays so while the page scrolls to it
    if (id && target.hasAttribute("data-report-section")) {
      clicked.current = { id, until: performance.now() + 900 };
      setActive(id);
    }
    target.scrollIntoView({ block: "start", behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth" });
  };

  const env = data.environment;
  const flags = allFlags(data);
  const older = olderBlocks(data);
  const simulated = isSimulated(data);
  const files = [data.md_validation && "demo1", data.md && "demo2", legs.length > 0 && `demo3${legs.length > 1 ? ` (${legs.map((entry) => entry.id).join(" + ")})` : ""}`, data.fep_binding && t("结合汇总", "binding summary")].filter(Boolean).join(" · ");
  return (
    <div ref={rootRef} className="rp min-h-full bg-page" data-dark={dark} lang={lang === "zh" ? "zh-CN" : "en"} onClick={onLink} data-report-root>
      <nav aria-label={t("报告的各节", "Sections of the report")} className="no-print sticky top-0 z-30 border-b border-rule bg-page">
        <div className="mx-auto flex max-w-[1440px] items-center gap-x-3 px-5">
          <ol className="flex min-w-0 flex-1 items-stretch overflow-x-auto">
            {REPORT_SECTIONS.map(([id, no, zh, en]) => (
              <li key={id} className="shrink-0">
                <a
                  href={`#${id}`}
                  aria-current={active === id ? "true" : undefined}
                  className={`flex h-10 items-center gap-1.5 border-b-2 px-2.5 text-[12.5px] no-underline ${active === id ? "border-ink font-semibold text-ink" : "border-transparent text-ink-2 hover:text-ink"}`}
                >
                  <span className="num text-[11px] text-ink-3">{no}</span>
                  {lang === "zh" ? zh : en}
                </a>
              </li>
            ))}
          </ol>
          {flags.length > 0 && (
            <a href="#quality" className="hidden shrink-0 no-underline lg:block" aria-label={t(`数据质量列表有 ${flags.length} 项：查看列表`, `${flags.length} entries in the data-quality list: show the list`)}>
              <FlagTag severity={flags.some((flag) => flag.severity === "crit") ? "crit" : "warn"}>{flags.length}</FlagTag>
            </a>
          )}
          {measured.length > 1 && (
            <div className="flex shrink-0 items-center gap-2">
              <span id="report-ensemble" className="label hidden md:inline">
                {t("系综", "Ensemble")}
              </span>
              <ToggleGroup type="single" size="sm" value={ensemble} onValueChange={(value) => value && setEnsemble(value as Ensemble)} aria-labelledby="report-ensemble">
                {ENSEMBLES.filter((e) => measured.includes(e)).map((e) => (
                  <ToggleGroupItem key={e} value={e}>
                    {e.toUpperCase()}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </div>
          )}
          <button type="button" className="btn h-8 shrink-0" onClick={print} aria-label={t("打印这份报告", "Print this report")}>
            <Printer size={13} aria-hidden />
            <span className="hidden sm:inline">{t("打印", "Print")}</span>
          </button>
        </div>
      </nav>

      <div className="mx-auto max-w-[1440px] px-5 pb-24">
        <header className="grid gap-x-10 gap-y-4 pt-7 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
          <div>
            <div className="label">
              {t("基准测试报告", "Benchmark report")} · OpenMM {env?.openmm ?? ""} {t("打开与不打开 cuPotential 插件", "with and without the cuPotential plugin")}
            </div>
            <h1 className="display mt-2.5 text-[clamp(26px,3.4vw,40px)] uppercase leading-[1] text-ink">
              cuPotential <span className="text-on">on</span> <span className="text-ink-3">vs</span> <span className="text-off">off</span>
            </h1>
            <p className="mt-2.5 max-w-[68ch] text-[14px] leading-relaxed text-ink-2">
              {t(
                "同一组模拟在同一块 GPU 上跑两遍：原版 OpenMM（OFF）与打开 NVIDIA cuPotential 插件（ON）。先是普通 MD 的吞吐量和物理一致性，再是一条蛋白-配体相对结合自由能的边。每个数字都带着它的单位、范围和数据质量标记。",
                "The same simulations run twice on one GPU: once with stock OpenMM (OFF), once with NVIDIA's cuPotential plugin switched on (ON). Plain molecular dynamics first (throughput, and whether it is the same physics), then one protein-ligand relative binding free energy edge. Every number carries its unit, its bounds and its data-quality mark.",
              )}
            </p>
          </div>
          <dl className="grid grid-cols-2 self-start border-l border-t border-rule text-[12.5px]">
            {(
              [
                [t("数据", "Data"), `${data.source === "measured" ? (simulated ? t("模拟运行", "simulated run") : t("实测", "measured")) : t("样例（合成）", "sample (synthetic)")}${flags.length ? ` · ${flaggedRunsWords(data.md) ? (lang === "zh" ? flaggedRunsWords(data.md)?.zh : flaggedRunsWords(data.md)?.en) : t(`数据质量列表 ${flags.length} 项`, `${flags.length} ${flags.length === 1 ? "entry" : "entries"} in the data-quality list`)}` : ""}`],
                [t("页面生成于", "Page built"), data.generated?.replace("T", " ").slice(0, 16) ?? "n/a"],
                [t("结果文件", "Result files"), `${files || t("无", "none")}${older.length ? ` · ${t("旧格式", "older format")}: ${older.join(", ")}` : ""}`],
                [t("测量于", "Measured"), `${env?.date?.slice(0, 16) ?? "n/a"}${env?.utc_offset ? ` UTC${env.utc_offset}` : ""}`],
              ] as [string, string][]
            ).map(([key, value]) => (
              <div key={key} className="border-b border-r border-rule bg-surface px-3 py-2">
                <dt className="label">{key}</dt>
                <dd className="num mt-1.5 text-ink">{value}</dd>
              </div>
            ))}
          </dl>
        </header>

        <Boundary name="01 Verdict">
          <Verdict data={data} structure={structure} ensemble={ensemble} />
        </Boundary>
        <Boundary name="02 MD throughput">
          <Throughput md={data.md} ensemble={ensemble} />
        </Boundary>
        <Boundary name="03 Scaling, efficiency, GPU behaviour">
          <ScalingAndGpu md={data.md} ensemble={ensemble} />
        </Boundary>
        <Boundary name="04 Agreement and accuracy">
          <Agreement md={data.md} />
        </Boundary>
        <Boundary name="05 Same physics">
          <Physics demo1={data.md_validation} structure={structure} structures={data.structures} />
        </Boundary>
        <Boundary name="06 FEP: the binding free energy">
          <Binding data={data} />
        </Boundary>
        <Boundary name="07 FEP, leg by leg">
          <FepLegs legs={legs} leg={leg} onLeg={setLeg} md={data.md} />
        </Boundary>
        <Boundary name="08 Time to solution">
          <TimeToSolution data={data} />
        </Boundary>
        <Boundary name="09 Method and provenance">
          <Method data={data} ensemble={ensemble} leg={leg} />
        </Boundary>

      </div>
    </div>
  );
}
