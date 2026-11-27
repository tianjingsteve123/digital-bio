/**
 * The residue strip under the 3D view: one cell per residue of the polymer, coloured by secondary
 * structure, with optional rows for a per-residue number (the C-alpha RMSF of each arm) and marks
 * for the residues of the binding pocket. Hovering a cell highlights the residue in the 3D view
 * (through `onHover`); a residue hovered in 3D is marked here (through `active`).
 *
 * A structure of several chains shows where each chain begins (a tick and the chain's letter) and
 * names the chain in its read-out ("B:GLN 150"). The numbers under the strip are those of the
 * prepared file unless `numbering` gives the offset to another numbering of the same chain (the
 * crystal numbering the binding site uses); the legend says which numbers they are.
 */
import { useMemo, useRef, useState } from "react";

import { useLang } from "@/i18n";
import { fixed, isNum } from "@/lib/format";
import { chainColor, legendFor } from "@/mol/engine";
import { rampColor, rampStops, ssColors } from "@/mol/palette";
import type { ThemeName } from "@/mol/palette";
import type { PdbResidue, SsCode } from "@/mol/pdb";

import type { ChainLabel, Numbering } from "./model";
import { useBox } from "./ui";

export interface StripRow {
  key: string;
  label: string;
  unit: string;
  values: (number | null | undefined)[];
  min: number;
  max: number;
}

export interface ResidueStripProps {
  residues: PdbResidue[];
  ss: SsCode[];
  theme: ThemeName;
  rows?: StripRow[];
  /** residue keys to mark (the binding pocket) */
  marked?: string[];
  markedLabel?: string;
  /** the 3D view above is coloured by position along the chain: the strip's legend says what its colours mean */
  byChainPosition?: boolean;
  /** the 3D view above is coloured by chain: the strip draws the chains in the same colours */
  byChain?: boolean;
  /** the chains of the structure, with what they are; boundaries and letters are drawn when there is more than one */
  chains?: ChainLabel[];
  /** another numbering of one chain: display number = number in the file + offset */
  numbering?: Numbering | null;
  /** the residue highlighted from outside (hovered in 3D) */
  active: string | null;
  onHover: (key: string | null) => void;
  onPick?: (key: string) => void;
}

const SS_WORD: Record<SsCode, [string, string]> = { H: ["螺旋", "helix"], E: ["折叠", "strand"], C: ["环区", "coil"] };

/** The number a residue is shown with: that of the prepared file, or shifted into the numbering the binding site uses. */
export function displayNumber(residue: { chain: string; resid: number }, numbering: Numbering | null | undefined): number {
  return numbering && (!numbering.chain || numbering.chain === residue.chain) ? residue.resid + numbering.offset : residue.resid;
}

export function ResidueStrip({ residues, ss, theme, rows = [], marked = [], markedLabel, byChainPosition = false, byChain = false, chains = [], numbering = null, active, onHover, onPick }: ResidueStripProps) {
  const { t, lang } = useLang();
  const chainLegend = useMemo(() => (byChainPosition ? legendFor("index", theme) : null), [byChainPosition, theme]);
  const [boxRef, box] = useBox<HTMLDivElement>();
  const [local, setLocal] = useState<number | null>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const ssColor = useMemo(() => ssColors(theme), [theme]);
  const count = residues.length;
  const labelW = 78;
  const plotW = Math.max(40, box.width - labelW - 8);
  const cell = plotW / Math.max(1, count);
  const markedSet = useMemo(() => new Set(marked), [marked]);
  const activeIndex = useMemo(() => (active ? residues.findIndex((r) => r.key === active) : -1), [active, residues]);
  const shown = local ?? (activeIndex >= 0 ? activeIndex : null);

  // runs of equal secondary structure, drawn as one rectangle each; a run ends where a chain does
  const runs = useMemo(() => {
    const out: { from: number; to: number; code: SsCode }[] = [];
    for (let i = 0; i < count; i++) {
      const last = out[out.length - 1];
      if (last && last.code === ss[i] && residues[i - 1]?.chain === residues[i].chain) last.to = i + 1;
      else out.push({ from: i, to: i + 1, code: ss[i] ?? "C" });
    }
    return out;
  }, [ss, count, residues]);

  // the stretch of the strip each chain takes, in the order of the file
  const segments = useMemo(() => {
    const out: { chain: string; from: number; to: number }[] = [];
    residues.forEach((residue, i) => {
      const last = out[out.length - 1];
      if (last && last.chain === residue.chain) last.to = i + 1;
      else out.push({ chain: residue.chain, from: i, to: i + 1 });
    });
    return out;
  }, [residues]);
  const several = segments.length > 1;

  const chainH = several ? 13 : 0;
  const ssH = 13;
  const rowH = 11;
  const markH = marked.length ? 13 : 0;
  const top = chainH + markH;
  const height = top + ssH + rows.length * (rowH + 2) + 14;
  const indexAt = (clientX: number): number | null => {
    const rect = svgRef.current?.getBoundingClientRect();
    if (!rect || !count) return null;
    const x = ((clientX - rect.left) / (rect.width || 1)) * box.width - labelW;
    if (x < 0 || x > plotW) return null;
    return Math.max(0, Math.min(count - 1, Math.floor(x / cell)));
  };
  const tickEvery = count > 400 ? 100 : count > 160 ? 50 : count > 60 ? 20 : 10;
  const shownResidue = shown !== null ? residues[shown] : null;
  const numbered = numbering ? segments.some((segment) => !numbering.chain || segment.chain === numbering.chain) : false;
  // tick labels keep clear of each other: a chain that restarts its numbers right after another ends would print two side by side
  const ticks = useMemo(() => {
    const out: { index: number; text: string }[] = [];
    let lastX = -Infinity;
    residues.forEach((residue, i) => {
      const number = displayNumber(residue, numbering);
      if (number % tickEvery !== 0) return;
      const x = (i + 0.5) * cell;
      if (x - lastX < 26) return;
      lastX = x;
      out.push({ index: i, text: String(number) });
    });
    return out;
  }, [residues, numbering, tickEvery, cell]);

  return (
    <div className="strip" ref={boxRef}>
      {box.width > 0 && count > 0 && (
        <svg
          ref={svgRef}
          width={box.width}
          height={height}
          viewBox={`0 0 ${box.width} ${height}`}
          className="block select-none"
          role="img"
          aria-label={t(`残基条带：${count} 个残基${several ? `，${segments.length} 条链` : ""}，按二级结构着色`, `Residue strip: ${count} residues${several ? ` in ${segments.length} chains` : ""} coloured by secondary structure`)}
          onPointerMove={(event) => {
            const index = indexAt(event.clientX);
            setLocal(index);
            onHover(index === null ? null : residues[index].key);
          }}
          onPointerLeave={() => {
            setLocal(null);
            onHover(null);
          }}
          onClick={(event) => {
            const index = indexAt(event.clientX);
            if (index !== null) onPick?.(residues[index].key);
          }}
        >
          {several && (
            <g data-strip-chains={segments.length}>
              <text className="axis-text" x={labelW - 6} y={chainH - 2} textAnchor="end">
                {t("链", "chain")}
              </text>
              {segments.map((segment, k) => {
                const name = chains.find((chain) => chain.id === segment.chain)?.name;
                const width = (segment.to - segment.from) * cell;
                const label = `${segment.chain}${name && width > 90 ? ` ${lang === "zh" ? name.zh : name.en}` : ""}`;
                return (
                  <g key={`${segment.chain}-${segment.from}`}>
                    {byChain && <rect x={labelW + segment.from * cell} y={chainH - 3} width={Math.max(1, width - 1)} height={2} fill={chainColor(k, theme)} />}
                    <text className="axis-text" x={labelW + segment.from * cell + 2} y={chainH - (byChain ? 5 : 2)} style={{ fill: "var(--ink)", fontWeight: 600 }}>
                      {label}
                    </text>
                    {k > 0 && <line x1={labelW + segment.from * cell} x2={labelW + segment.from * cell} y1={0} y2={height - 13} stroke="var(--ink)" strokeWidth={1} />}
                  </g>
                );
              })}
            </g>
          )}
          {markH > 0 && (
            <g data-strip-marked={marked.length}>
              <text className="axis-text" x={labelW - 6} y={chainH + markH - 3} textAnchor="end">
                {markedLabel ?? ""}
              </text>
              {residues.map((r, i) => (markedSet.has(r.key) ? <rect key={r.key} x={labelW + i * cell} y={chainH + 4} width={Math.max(1.5, cell)} height={5} fill="var(--ink)" /> : null))}
            </g>
          )}
          <text className="axis-text" x={labelW - 6} y={top + ssH - 2} textAnchor="end">
            {t("二级结构", "sec. str.")}
          </text>
          {/* coil as a thin line, helix and strand as blocks: the shape carries the class, the colour repeats it */}
          <rect x={labelW} y={top + ssH / 2 - 1} width={plotW} height={2} fill={ssColor.C} opacity={0.7} />
          {runs.map((run) => (run.code === "C" ? null : <rect key={run.from} x={labelW + run.from * cell} y={top + (run.code === "E" ? 2 : 0)} width={Math.max(1, (run.to - run.from) * cell - 0.5)} height={run.code === "E" ? ssH - 4 : ssH} fill={ssColor[run.code]} />))}
          {rows.map((row, r) => {
            const y = top + ssH + 3 + r * (rowH + 2);
            return (
              <g key={row.key}>
                <text className="axis-text" x={labelW - 6} y={y + rowH - 1} textAnchor="end">
                  {row.label}
                </text>
                {row.values.map((value, i) =>
                  isNum(value) ? <rect key={i} x={labelW + i * cell} y={y} width={cell + 0.4} height={rowH} fill={rampColor(row.max > row.min ? (value - row.min) / (row.max - row.min) : 0, theme)} /> : null,
                )}
              </g>
            );
          })}
          {ticks.map((tick) => (
            <text key={tick.index} className="axis-text" x={labelW + (tick.index + 0.5) * cell} y={height - 2} textAnchor="middle">
              {tick.text}
            </text>
          ))}
          {shown !== null && <rect x={labelW + shown * cell - 0.5} y={0} width={Math.max(2, cell + 1)} height={height - 13} fill="none" stroke="var(--ink)" strokeWidth={1.4} pointerEvents="none" />}
        </svg>
      )}
      <div className="strip-readout" aria-live="off" data-strip-numbering={numbered ? "linked" : "file"}>
        {shownResidue && shown !== null ? (
          <>
            <span className="font-semibold text-ink">
              {several ? `${shownResidue.chain}:` : ""}
              {shownResidue.resname} {displayNumber(shownResidue, numbering)}
            </span>
            {numbered && displayNumber(shownResidue, numbering) !== shownResidue.resid && <span className="text-ink-3"> ({t(`文件里第 ${shownResidue.resid} 个`, `${shownResidue.resid} in the file`)})</span>}
            <span> · {t(...SS_WORD[ss[shown] ?? "C"])}</span>
            {rows.map((row) => (
              <span key={row.key}>
                {" "}
                · {row.label} {isNum(row.values[shown]) ? `${fixed(row.values[shown], 2)} ${row.unit}` : "n/a"}
              </span>
            ))}
            {markedSet.has(shownResidue.key) && markedLabel ? <span> · {markedLabel}</span> : null}
          </>
        ) : (
          <span className="flex flex-wrap items-center gap-x-3">
            {(["H", "E", "C"] as const).map((code) => (
              <span key={code} className="inline-flex items-center gap-1">
                <span className="inline-block w-3" style={{ height: code === "C" ? 2 : code === "E" ? 6 : 9, background: ssColor[code] }} aria-hidden />
                {t(...SS_WORD[code])}
              </span>
            ))}
            {rows.length > 0 && (
              <span className="inline-flex items-center gap-1">
                <span className="inline-block h-2 w-8" style={{ background: `linear-gradient(to right, ${rampStops(theme).join(", ")})` }} aria-hidden />
                {rows[0].label.split(" ")[0]} {fixed(rows[0].min, 1)}–{fixed(rows[0].max, 1)} {rows[0].unit}
              </span>
            )}
            {chainLegend?.kind === "ramp" && (
              <span className="inline-flex items-center gap-1">
                {t("三维视图", "3D view")}: {lang === "zh" ? chainLegend.lowLabel.zh : chainLegend.lowLabel.en}
                <span className="inline-block h-2 w-10" style={{ background: `linear-gradient(to right, ${chainLegend.stops.join(", ")})` }} aria-hidden />
                {lang === "zh" ? chainLegend.highLabel.zh : chainLegend.highLabel.en}
              </span>
            )}
            {/* which numbers stand under the strip: the file's own, or those the binding site uses */}
            <span data-numbering-words>
              {numbered && numbering
                ? t(`${numbering.target} 编号（文件里的序号 ${numbering.offset > 0 ? "+" : "−"} ${Math.abs(numbering.offset)}）`, `${numbering.target} numbering (file number ${numbering.offset > 0 ? "+" : "−"} ${Math.abs(numbering.offset)})`)
                : t("制备文件里的序号", "number in the prepared file")}
            </span>
            <span className="text-ink-3">{t("悬停残基：三维视图同步高亮", "hover a residue: it lights up in the 3D view")}</span>
          </span>
        )}
      </div>
    </div>
  );
}
