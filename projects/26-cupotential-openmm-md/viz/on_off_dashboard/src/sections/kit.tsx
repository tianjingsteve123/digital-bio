/**
 * Furniture shared by the sections of the report and the scenes of the story: section frame,
 * status mark, flag and note marks, the one-sentence finding, stat tile, key-value sheet, empty
 * state, reproducer command, leg switch, error boundary. Every word it prints itself exists in
 * both languages of the page.
 */
import { AlertTriangle, Check, Copy, Info, Minus, X } from "lucide-react";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { pick, useLang } from "@/i18n";
import type { Leg } from "@/lib/derive";
import type { Flag } from "@/lib/quality";
import { cn } from "@/lib/utils";
import type { Finding } from "@/lib/verdict";
import "./report.css";

/** True when a CSS colour is dark: "#0b0d0c", "rgb(11, 13, 12)". Anything else counts as not dark. */
function isDarkColor(color: string): boolean {
  const hex = color.trim().match(/^#([0-9a-f]{6})$/i);
  const rgb = color.match(/rgba?\(\s*([\d.]+)[,\s]+([\d.]+)[,\s]+([\d.]+)/i);
  const channels = hex ? [0, 2, 4].map((at) => parseInt(hex[1].slice(at, at + 2), 16)) : rgb ? rgb.slice(1, 4).map(Number) : null;
  return channels !== null && 0.2126 * channels[0] + 0.7152 * channels[1] + 0.0722 * channels[2] < 128;
}

/** The theme as the document shows it: the page background token, else the class or data-theme of <html>. */
function readDark(): boolean {
  const root = document.documentElement;
  const token = window.getComputedStyle(root).getPropertyValue("--page");
  return token.trim() ? isDarkColor(token) : root.classList.contains("dark") || root.dataset.theme === "dark";
}

/**
 * Whether the page is in its dark theme. With `theme` given, that is the answer. Without it the
 * page background token (--page) is read from the document and read again whenever the class or
 * the data-theme attribute of <html> or <body> changes, so the answer does not depend on how the
 * application names its themes. It drives the one style that cannot follow a colour token: a 2D
 * depiction of a ligand is a black-on-white image and has to be inverted on a dark surface.
 */
export function useDark(theme?: "dark" | "light"): boolean {
  const [observed, setObserved] = useState<boolean>(readDark);
  useEffect(() => {
    if (theme) return;
    // a theme that the application applies after this component has mounted arrives as an attribute change
    const update = () => setObserved(readDark());
    const observer = new MutationObserver(update);
    for (const element of [document.documentElement, document.body]) observer.observe(element, { attributes: true, attributeFilter: ["class", "data-theme", "style"] });
    const media = window.matchMedia("(prefers-color-scheme: dark)");
    media.addEventListener("change", update);
    return () => {
      observer.disconnect();
      media.removeEventListener("change", update);
    };
  }, [theme]);
  return theme ? theme === "dark" : observed;
}

/** A numbered section of the report: ruler edge, number, title, and the lead paragraph beside it. */
export function Section({ id, no, title, lead, children }: { id: string; no: string; title: string; lead?: ReactNode; children: ReactNode }) {
  return (
    <section id={id} aria-labelledby={`${id}-title`} className="scroll-mt-16 pt-12" data-report-section>
      <div className="ruler" />
      <header className="grid gap-x-8 gap-y-3 pb-5 pt-4 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="flex items-baseline gap-3">
          <span className="num text-[13px] font-semibold text-ink-3">{no}</span>
          <h2 id={`${id}-title`} className="display text-[26px] uppercase leading-[1.05] text-ink">
            {title}
          </h2>
        </div>
        {lead && <div className="prose-note lg:pt-0.5">{lead}</div>}
      </header>
      <div className="space-y-5">{children}</div>
    </section>
  );
}

/** A status that never relies on colour alone: icon and label, the colour only supports them. */
export function Status({ kind, children, className }: { kind: "good" | "warn" | "crit" | "none"; children: ReactNode; className?: string }) {
  const Icon = kind === "good" ? Check : kind === "warn" ? AlertTriangle : kind === "crit" ? X : Minus;
  // --warn-ink, not --warn: the yellow itself is too faint on paper to carry an icon
  const color = kind === "good" ? "var(--good)" : kind === "warn" ? "var(--warn-ink)" : kind === "crit" ? "var(--crit)" : "var(--ink-3)";
  return (
    <span className={cn("inline-flex items-baseline gap-1 text-[12px] text-ink-2", className)}>
      <Icon size={13} strokeWidth={kind === "warn" ? 2.4 : 3} className="shrink-0 translate-y-[2px]" style={{ color }} aria-hidden />
      <span>{children}</span>
    </span>
  );
}

/**
 * The mark a flagged number wears wherever it is printed: a filled warning sign with a short
 * label. It is deliberately louder than a Status line, because a reader who takes a flagged
 * number for a clean one has been misled.
 */
export function FlagTag({ children, severity = "warn", className }: { children: ReactNode; severity?: "warn" | "crit"; className?: string }) {
  return (
    <span className={cn("flag-tag", severity === "crit" && "flag-tag-crit", className)}>
      <AlertTriangle size={12} strokeWidth={2.6} className="shrink-0" aria-hidden />
      <span>{children}</span>
    </span>
  );
}

/**
 * A string quoted word for word from a result file (a description, a reason, a command): data, not
 * a sentence of this page. It is marked as such, so that it stays in the language the file wrote it
 * in and nothing mistakes it for untranslated text of the page.
 */
export function Verbatim({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span lang="en" data-verbatim className={className}>
      {children}
    </span>
  );
}

/**
 * A computed sentence that quotes strings of a result file: each quoted string is marked as
 * Verbatim (it stays in the language the file wrote it in), the rest is the page's own text.
 */
export function Quoted({ text, quotes }: { text: string; quotes?: (string | null | undefined)[] }): ReactNode {
  const parts = (quotes ?? []).filter((quote): quote is string => typeof quote === "string" && quote.length > 0 && text.includes(quote));
  if (!parts.length) return text;
  const out: ReactNode[] = [];
  let rest = text;
  let key = 0;
  while (rest) {
    // the quote that comes first in what is left
    const next = parts.map((quote) => ({ quote, at: rest.indexOf(quote) })).filter((hit) => hit.at >= 0).sort((a, b) => a.at - b.at)[0];
    if (!next) break;
    if (next.at > 0) out.push(rest.slice(0, next.at));
    out.push(<Verbatim key={key++}>{next.quote}</Verbatim>);
    rest = rest.slice(next.at + next.quote.length);
  }
  if (rest) out.push(rest);
  return <>{out}</>;
}

/** A note: a condition the run records beside its numbers, not a blemish. Quieter than a flag, never yellow. */
export function NoteTag({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={cn("note-tag", className)}>
      <Info size={12} strokeWidth={2.2} className="shrink-0 text-ink-3" aria-hidden />
      <span>{children}</span>
    </span>
  );
}

/** The data-quality flags of a block as a list: severity mark, scope, the flag in one sentence, a link to its section. */
export function FlagList({ flags, link = true, clamp = false, className }: { flags: Flag[]; link?: boolean; /** at most two lines per flag: for a list that has to fit a scene */ clamp?: boolean; className?: string }) {
  const { t, lang } = useLang();
  return (
    <ul className={cn("divide-y divide-rule text-[12.5px] leading-snug text-ink-2", className)}>
      {flags.map((flag) => (
        <li key={flag.id} className={cn("grid grid-cols-[18px_46px_minmax(0,1fr)] items-baseline gap-x-2", clamp ? "py-1.5" : "py-2")}>
          {flag.severity === "crit" ? (
            <X size={13} strokeWidth={3} className="translate-y-[2px]" style={{ color: "var(--crit)" }} aria-label={t("不是测量结果", "not a measurement")} />
          ) : (
            <AlertTriangle size={13} strokeWidth={2.4} className="translate-y-[2px]" style={{ color: "var(--warn-ink)" }} aria-label={t("带标记", "flagged")} />
          )}
          <span className="label pt-px">{flag.scope}</span>
          <span className={cn("min-w-0 break-words text-ink", clamp && "line-clamp-2")} title={clamp ? pick(flag.text, lang) : undefined}>
            <Quoted text={pick(flag.text, lang)} quotes={flag.quotes} />
            {link && flag.section !== "verdict" && (
              <>
                {" "}
                <a href={`#${flag.section}`} className="whitespace-nowrap text-ink-2 underline decoration-rule underline-offset-2 hover:text-ink hover:decoration-ink">
                  {t("去看这一节", "go to the section")}
                </a>
              </>
            )}
          </span>
        </li>
      ))}
    </ul>
  );
}

/** The one sentence a panel or a scene states; a flagged one wears the flag sign in front. A number never breaks across two lines. */
export function FindingLine({ finding, className }: { finding: Finding; className?: string }) {
  const { t, lang } = useLang();
  const text = pick(finding.text, lang);
  return (
    <p className={cn("finding", className)}>
      {finding.flagged && (
        <FlagTag className="flag-sm mr-2 translate-y-[-2px] align-middle" severity="warn">
          {t("带标记", "flagged")}
        </FlagTag>
      )}
      {lang === "zh" || finding.quotes?.length
        ? <Quoted text={text} quotes={finding.quotes} />
        : text.split(/(\s+)/).map((token, index) =>
            /\d/.test(token) ? (
              <span key={index} className="whitespace-nowrap">
                {token}
              </span>
            ) : (
              token
            ),
          )}
    </p>
  );
}

/**
 * One line of text that always fits its container on a single line: the font size is the
 * largest value between `min` and `max` (px) at which the text is no wider than the box. Text
 * width is proportional to font size, so one measurement at a reference size gives the size as a
 * share of the box's width. It is written in container units (cqw), so it holds at every width
 * without measuring again: also on the printed sheet, which is laid out narrower than the screen
 * and where no script runs between the layout and the paper. Measured again when the web fonts
 * have loaded.
 */
export function FitLine({ children, max, min = 28, className }: { children: ReactNode; max: number; min?: number; className?: string }) {
  const boxRef = useRef<HTMLDivElement>(null);
  const textRef = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => {
    const box = boxRef.current;
    const text = textRef.current;
    if (!box || !text) return;
    const fit = () => {
      const reference = 100;
      text.style.fontSize = `${reference}px`;
      // the layout width (not the painted one: an ancestor may be scaled, as the stage of the story is)
      const natural = text.offsetWidth;
      // 0.98: a hair of slack, so that sub-pixel rounding never pushes the last glyph out of the box.
      // First in pixels for the width the box has now (what an engine without container units keeps), then in container units.
      const available = box.clientWidth;
      const size = natural > 0 && available > 0 ? Math.floor(((reference * available) / natural) * 0.98) : max;
      text.style.fontSize = `${Math.max(min, Math.min(max, size))}px`;
      if (natural > 0) text.style.fontSize = `clamp(${min}px, ${(((reference * 100) / natural) * 0.98).toFixed(3)}cqw, ${max}px)`;
    };
    fit();
    let live = true;
    void document.fonts?.ready.then(() => live && fit());
    return () => {
      live = false;
    };
  });
  return (
    <div ref={boxRef} className={cn("w-full min-w-0", className)} style={{ containerType: "inline-size" }}>
      <span ref={textRef} className="inline-block whitespace-nowrap align-bottom" style={{ fontSize: min }}>
        {children}
      </span>
    </div>
  );
}

/** A datasheet block of field / value pairs; `prose` sets the values in the text face instead of the mono, `compact` tightens it for a scene of the story. */
export function KeyValues({ rows, className, prose = false, compact = false }: { rows: [string, ReactNode][]; className?: string; prose?: boolean; compact?: boolean }) {
  return (
    <dl className={cn("grid gap-x-4 text-[12.5px]", compact ? "grid-cols-[minmax(74px,max-content)_minmax(0,1fr)] gap-x-3" : "grid-cols-[minmax(110px,max-content)_minmax(0,1fr)]", className)}>
      {rows.map(([key, value]) => (
        <div key={key} className="contents">
          <dt className={cn("label border-t border-rule leading-tight", compact ? "py-[7px]" : "py-2")}>{key}</dt>
          <dd className={cn("min-w-0 break-words border-t border-rule text-ink", compact ? "py-1" : "py-1.5", prose ? "leading-snug" : "num")}>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Empty state of a block that has no result file yet: says what is missing and how to produce it. */
export function Empty({ what, command, children }: { what: string; command?: string; children?: ReactNode }) {
  const { t } = useLang();
  return (
    <div className="panel border-dashed px-5 py-7">
      <div className="label">{t("没有数据", "no data")}</div>
      <p className="mt-2 text-[15px] font-semibold text-ink">{what}</p>
      {children && <p className="prose-note mt-1">{children}</p>}
      {command && (
        <p className="mt-3 text-[12.5px] text-ink-2">
          {t("先运行 ", "Produce it with ")}
          <code className="code">{command}</code>
          {t("，再用 ", ", then rebuild this page with ")}
          <code className="code">bash build.sh</code>
          {t(" 重建页面。", ".")}
        </p>
      )}
    </div>
  );
}

/** A reproducer command, selectable as one line, with a button that copies it. */
export function Command({ children }: { children: string }) {
  const { t } = useLang();
  const [copied, setCopied] = useState(false);
  const copy = () => {
    // the clipboard API needs a secure context; a page opened from file:// may refuse it, the text stays selectable
    void navigator.clipboard
      ?.writeText(children)
      .then(() => {
        setCopied(true);
        window.setTimeout(() => setCopied(false), 1600);
      })
      .catch(() => undefined);
  };
  return (
    <div className="flex items-stretch border border-rule bg-surface-2">
      <pre className="num min-w-0 flex-1 overflow-x-auto whitespace-pre px-3 py-2 text-[12px] leading-relaxed text-ink">{children}</pre>
      <button type="button" onClick={copy} className="no-print flex shrink-0 items-center gap-1.5 border-l border-rule px-2.5 text-[11px] text-ink-2 hover:bg-surface hover:text-ink" aria-label={t("复制这条命令", "Copy this command")}>
        {copied ? <Check size={13} aria-hidden /> : <Copy size={13} aria-hidden />}
        <span className="num">{copied ? t("已复制", "copied") : t("复制", "copy")}</span>
      </button>
    </div>
  );
}

/** The switch between the legs of the FEP edge (complex, solvent); nothing when the data set has one leg. */
export function LegSwitch({ legs, leg, onLeg, id, extra }: { legs: Leg[]; leg: string | null; onLeg: (leg: string) => void; id: string; /** a third choice after the legs: [value, label] */ extra?: [string, string] }) {
  const { t, lang } = useLang();
  if (legs.length < 2 && !extra) return null;
  return (
    <div className="flex items-center gap-2">
      <span id={id} className="label">
        {t("哪一支", "Leg")}
      </span>
      <ToggleGroup type="single" size="sm" value={leg ?? legs[0]?.id} onValueChange={(value) => value && onLeg(value)} aria-labelledby={id}>
        {legs.map((entry) => (
          <ToggleGroupItem key={entry.id} value={entry.id} title={pick(entry.whatBi, lang)}>
            {lang === "zh" ? entry.labelBi.zh : entry.id}
          </ToggleGroupItem>
        ))}
        {extra && <ToggleGroupItem value={extra[0]}>{extra[1]}</ToggleGroupItem>}
      </ToggleGroup>
    </div>
  );
}

/** The page's one error boundary (src/components/kit.tsx): a section that cannot be drawn costs that section only. */
export { Boundary } from "@/components/kit";
