/**
 * Figure: the frame every chart sits in. It owns the title, the legend, the chart/table switch
 * (the table is the accessible twin of the chart: every plotted number, no hover needed), the
 * responsive width and the one tooltip that all marks inside it share.
 */
import { createContext, useCallback, useContext, useLayoutEffect, useMemo, useRef, useState } from "react";
import type { ReactNode, RefObject } from "react";

import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { useLang } from "@/i18n";
import { cn } from "@/lib/utils";
import { WarnGlyph } from "./marks";

export interface TableSpec {
  head: string[];
  rows: (string | number)[][];
}

export interface LegendItem {
  label: string;
  color: string;
  /** mirrors the mark: rect for bars and areas, line for lines, dash for a projection, dot / ring for points, band for ranges, warn for the data-quality sign */
  shape?: "rect" | "line" | "dash" | "dot" | "ring" | "band" | "tick" | "warn";
}

interface TipState {
  x: number;
  y: number;
  flipX: boolean;
  flipY: boolean;
  content: ReactNode;
}

export interface TipApi {
  /** show the tooltip at a pointer position (client coordinates) */
  show: (clientX: number, clientY: number, content: ReactNode) => void;
  /** show the tooltip next to an element: the keyboard-focus equivalent of hovering it */
  showAt: (element: Element, content: ReactNode) => void;
  hide: () => void;
}

const TipContext = createContext<TipApi>({ show: () => {}, showAt: () => {}, hide: () => {} });

/** The tooltip of the enclosing Figure. */
export function useTip(): TipApi {
  return useContext(TipContext);
}

/**
 * Width of an element's content box (padding excluded), kept current with a ResizeObserver and
 * the window's resize event. It is measured before the first paint, and a hidden element keeps
 * its last drawable width, so a chart is never laid out against a width of zero.
 */
export function useWidth<T extends HTMLElement>(): [RefObject<T>, number] {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const element = ref.current;
    if (!element) return;
    const measure = () => {
      const style = window.getComputedStyle(element);
      const next = Math.round(element.clientWidth - parseFloat(style.paddingLeft) - parseFloat(style.paddingRight));
      setWidth((current) => (next > 0 ? next : current));
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    window.addEventListener("resize", measure);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, []);
  return [ref, width];
}

/** Legend key that mirrors the mark it stands for. */
export function Swatch({ color, shape = "rect" }: { color: string; shape?: LegendItem["shape"] }) {
  const common = { width: 16, height: 12, "aria-hidden": true } as const;
  if (shape === "line")
    return (
      <svg {...common}>
        <line x1="1" x2="15" y1="6" y2="6" stroke={color} strokeWidth="2" strokeLinecap="round" />
      </svg>
    );
  if (shape === "dash")
    return (
      <svg {...common} width={22}>
        <line x1="1" x2="21" y1="6" y2="6" stroke={color} strokeWidth="2" strokeLinecap="round" strokeDasharray="5 4" />
      </svg>
    );
  if (shape === "warn")
    return (
      <svg {...common}>
        <WarnGlyph x={8} y={6} size={12} />
      </svg>
    );
  if (shape === "dot")
    return (
      <svg {...common}>
        <circle cx="8" cy="6" r="4.5" fill={color} />
      </svg>
    );
  if (shape === "ring")
    return (
      <svg {...common}>
        <circle cx="8" cy="6" r="3.5" fill="var(--surface)" stroke={color} strokeWidth="2" />
      </svg>
    );
  if (shape === "band")
    return (
      <svg {...common}>
        <rect x="1" y="1" width="14" height="10" fill={color} opacity="0.22" />
      </svg>
    );
  if (shape === "tick")
    return (
      <svg {...common}>
        <line x1="8" x2="8" y1="1" y2="11" stroke={color} strokeWidth="2" />
      </svg>
    );
  return (
    <svg {...common}>
      <rect x="2" y="1" width="12" height="10" rx="1" fill={color} />
    </svg>
  );
}

/** A row of legend entries; text stays in ink, identity comes from the key beside it. */
export function Legend({ items }: { items: LegendItem[] }) {
  return (
    <ul className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[12px] text-ink-2">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <Swatch color={item.color} shape={item.shape} />
          <span>{item.label}</span>
        </li>
      ))}
    </ul>
  );
}

/** The table twin of a chart. `dense`: narrower cells, for a table that has to fit a scene of the presenter. */
export function DataTable({ table, className, dense = false, caption }: { table: TableSpec; className?: string; dense?: boolean; /** what the table is of (the title of its figure): read out with the table, not drawn a second time */ caption?: string }) {
  const pad = dense ? "px-1.5" : "px-2.5";
  return (
    <Table className={cn("text-[12.5px]", className)}>
      {caption && <caption className="sr-only">{caption}</caption>}
      <TableHeader>
        <TableRow className="hover:bg-transparent">
          {table.head.map((cell, i) => (
            <TableHead key={i} className={cn("colhead h-8 pb-1.5 align-bottom", pad, !dense && "whitespace-nowrap", i > 0 && "text-right")}>
              {cell}
            </TableHead>
          ))}
        </TableRow>
      </TableHeader>
      <TableBody>
        {table.rows.map((row, r) => (
          <TableRow key={r}>
            {row.map((cell, i) => (
              <TableCell key={i} className={cn("whitespace-nowrap py-1.5", pad, i > 0 ? "num text-right" : "text-ink")}>
                {cell}
              </TableCell>
            ))}
          </TableRow>
        ))}
      </TableBody>
    </Table>
  );
}

interface FigureProps {
  title: string;
  /** what is plotted and in which unit */
  subtitle?: ReactNode;
  legend?: LegendItem[];
  table?: TableSpec;
  /** caption under the chart: how to read it, what it does not show (English) */
  note?: ReactNode;
  /** the same caption in Chinese, with the same computed numbers: shown instead of `note` when the page is in Chinese */
  noteZh?: ReactNode;
  className?: string;
  /**
   * Take the height of the box the figure sits in (a scene of the presenter): the chart is then
   * told the height that is left for it, and the table view scrolls inside the figure.
   */
  fill?: boolean;
  /** `height` is 0 unless the figure fills its box */
  children: (width: number, height: number) => ReactNode;
}

export function Figure({ title, subtitle, legend, table, note, noteZh, className, fill = false, children }: FigureProps) {
  const { t, lang } = useLang();
  const [view, setView] = useState<"chart" | "table">("chart");
  const [bodyRef, width] = useWidth<HTMLDivElement>();
  const chartRef = useRef<HTMLDivElement>(null);
  const [room, setRoom] = useState(0);
  const frameRef = useRef<HTMLElement>(null);
  const [tip, setTip] = useState<TipState | null>(null);

  // the height that is left for the chart when the figure fills its box
  useLayoutEffect(() => {
    const element = chartRef.current;
    if (!fill || !element) return;
    const measure = () => setRoom(Math.round(element.clientHeight));
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [fill, view]);

  const show = useCallback((clientX: number, clientY: number, content: ReactNode) => {
    const frame = frameRef.current;
    if (!frame) return;
    const box = frame.getBoundingClientRect();
    // the figure can be magnified on screen (the presenter's stage): pointer positions are brought back to its own pixels
    const zoom = frame.offsetWidth > 0 ? box.width / frame.offsetWidth : 1;
    const x = (clientX - box.left) / zoom;
    const y = (clientY - box.top) / zoom;
    // the tooltip opens away from the nearer edge, so it never leaves the figure
    setTip({ x, y, flipX: x > frame.offsetWidth * 0.55, flipY: y > frame.offsetHeight * 0.6 && y > 180, content });
  }, []);
  const api = useMemo<TipApi>(
    () => ({
      show,
      showAt: (element, content) => {
        const box = element.getBoundingClientRect();
        show(box.left + box.width / 2, box.top + box.height / 2, content);
      },
      hide: () => setTip(null),
    }),
    [show],
  );

  return (
    <figure ref={frameRef} className={cn("panel relative flex flex-col", fill && "h-full min-h-0", className)}>
      <header className={cn("flex items-start justify-between gap-x-4 border-b border-rule px-4", fill ? "py-2" : "py-3")}>
        <div className="min-w-0 flex-1">
          <h3 className="text-[15px] font-semibold leading-snug text-ink">{title}</h3>
          {subtitle && <p className="mt-0.5 text-[12.5px] leading-snug text-ink-3">{subtitle}</p>}
        </div>
        {table && (
          <ToggleGroup
            type="single"
            size="sm"
            value={view}
            onValueChange={(value) => value && setView(value as "chart" | "table")}
            aria-label={t(`${title}：图或表`, `${title}: chart or table view`)}
            className="no-print shrink-0"
          >
            <ToggleGroupItem value="chart">{t("图", "Chart")}</ToggleGroupItem>
            <ToggleGroupItem value="table">{t("表", "Table")}</ToggleGroupItem>
          </ToggleGroup>
        )}
      </header>
      <div ref={bodyRef} className={cn("min-w-0 flex-1 px-4 pb-3", fill ? "flex min-h-0 flex-col pt-2" : "pt-3")}>
        {view === "table" && table ? (
          <div className={cn("overflow-auto", fill ? "min-h-0 flex-1" : "max-h-[480px]")}>
            <DataTable table={table} dense={fill} caption={typeof title === "string" ? title : undefined} />
          </div>
        ) : (
          <TipContext.Provider value={api}>
            {legend && legend.length > 1 && (
              <div className="mb-2 shrink-0">
                <Legend items={legend} />
              </div>
            )}
            {fill ? (
              <div ref={chartRef} className="min-h-0 flex-1 overflow-hidden">
                {width > 0 && room > 0 && children(width, room)}
              </div>
            ) : (
              width > 0 && children(width, 0)
            )}
          </TipContext.Provider>
        )}
      </div>
      {(note || noteZh) && (
        <figcaption className="border-t border-rule px-4 py-2.5 text-[12.5px] leading-relaxed text-ink-2">
          {/* one language at a time: the Chinese caption carries the same computed numbers as the English one */}
          {lang === "zh" && noteZh ? <div lang="zh-Hans">{noteZh}</div> : note}
        </figcaption>
      )}
      {tip && view === "chart" && (
        <div
          role="status"
          className="pointer-events-none absolute z-20 min-w-[150px] max-w-[380px] rounded-sm px-3 py-2 text-[12px] leading-snug shadow-lg"
          style={{
            left: tip.x,
            top: tip.y,
            background: "var(--tip)",
            color: "var(--tip-ink)",
            transform: `translate(${tip.flipX ? "calc(-100% - 14px)" : "14px"}, ${tip.flipY ? "calc(-100% - 12px)" : "14px"})`,
          }}
        >
          {tip.content}
        </div>
      )}
    </figure>
  );
}

/** Tooltip heading: what the pointer is on. */
export function TipTitle({ children }: { children: ReactNode }) {
  return (
    <div className="mb-1.5 border-b pb-1 font-mono text-[11px] tracking-wide" style={{ color: "var(--tip-ink-2)", borderColor: "color-mix(in srgb, var(--tip-ink) 25%, transparent)" }}>
      {children}
    </div>
  );
}

/** A series colour as it must be drawn on the tooltip: the page ink is the tooltip's own surface, so it maps to the tooltip ink. */
function onTip(color: string | undefined): string {
  return color === "var(--ink)" ? "var(--tip-ink)" : (color ?? "transparent");
}

/** Tooltip row: a short stroke of the series colour, the value (strong), then its label. */
export function TipRow({ color, value, label }: { color?: string; value: ReactNode; label: ReactNode }) {
  return (
    <div className="flex items-baseline gap-2 py-px">
      <span className="inline-block h-[2px] w-3 shrink-0 -translate-y-[3px]" style={{ background: onTip(color) }} />
      <span className="num font-semibold">{value}</span>
      <span style={{ color: "var(--tip-ink-2)" }}>{label}</span>
    </div>
  );
}

/** Tooltip block for the data-quality flags of the hovered mark: the warning sign and each flag in words. Nothing without flags. */
export function TipFlags({ flags }: { flags: string[] | undefined }) {
  if (!flags?.length) return null;
  return (
    <div className="mt-1.5 space-y-0.5 border-t pt-1.5" style={{ borderColor: "color-mix(in srgb, var(--tip-ink) 25%, transparent)" }}>
      {flags.map((flag) => (
        <div key={flag} className="flex items-start gap-1.5">
          <svg width="13" height="12" className="mt-px shrink-0" aria-hidden>
            <WarnGlyph x={6.5} y={6} size={11} />
          </svg>
          <span>{flag}</span>
        </div>
      ))}
    </div>
  );
}

/** Tooltip grid: one metric per row, one column per arm. */
export function TipGrid({ head, rows }: { head: { label: string; color?: string }[]; rows: [string, ...ReactNode[]][] }) {
  return (
    <table className="num w-full border-collapse text-[11.5px]">
      <thead>
        <tr>
          <th />
          {head.map((h) => (
            <th key={h.label} className="pb-1 pl-3 text-right font-semibold">
              <span className="mr-1.5 inline-block h-[2px] w-3 -translate-y-[3px]" style={{ background: onTip(h.color) }} />
              {h.label}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {rows.map(([label, ...cells]) => (
          <tr key={label}>
            <td className="pr-2 font-sans" style={{ color: "var(--tip-ink-2)" }}>
              {label}
            </td>
            {cells.map((cell, i) => (
              <td key={i} className="whitespace-nowrap pl-3 text-right">
                {cell}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}
