/** Small controls of the workbench: segmented choice, check, status badge, panel, copy button, box-size hook. */
import { AlertTriangle, Check, ChevronDown, Copy, Info, Minus, X } from "lucide-react";
import { useCallback, useEffect, useId, useRef, useState } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";

/** Width and height of the content box of an element (its padding left out), kept current with a ResizeObserver. */
export function useBox<T extends HTMLElement>(): [(element: T | null) => void, { width: number; height: number }] {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const observer = useRef<ResizeObserver | null>(null);
  const ref = useCallback((element: T | null) => {
    observer.current?.disconnect();
    observer.current = null;
    if (!element) return;
    const update = () => {
      const style = getComputedStyle(element);
      const width = Math.max(0, element.clientWidth - (Number.parseFloat(style.paddingLeft) || 0) - (Number.parseFloat(style.paddingRight) || 0));
      const height = Math.max(0, element.clientHeight - (Number.parseFloat(style.paddingTop) || 0) - (Number.parseFloat(style.paddingBottom) || 0));
      setSize((current) => (current.width === width && current.height === height ? current : { width, height }));
    };
    update();
    observer.current = new ResizeObserver(update);
    observer.current.observe(element);
  }, []);
  useEffect(() => () => observer.current?.disconnect(), []);
  return [ref, size];
}

export interface Choice<T extends string> {
  value: T;
  label: string;
  /** what the choice does, as a tooltip; also when it is disabled, why */
  title?: string;
  disabled?: boolean;
}

/** One choice out of a few, as a radio group of buttons; arrow keys move the choice. */
export function Segmented<T extends string>({ value, choices, onChange, label, className }: { value: T; choices: Choice<T>[]; onChange: (value: T) => void; label: string; className?: string }) {
  const onKey = (event: React.KeyboardEvent<HTMLDivElement>) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    const enabled = choices.filter((choice) => !choice.disabled);
    const at = enabled.findIndex((choice) => choice.value === value);
    const next = enabled[(at + (event.key === "ArrowRight" ? 1 : -1) + enabled.length) % enabled.length];
    if (!next) return;
    event.preventDefault();
    event.stopPropagation();
    onChange(next.value);
    (event.currentTarget.querySelector(`[data-value="${next.value}"]`) as HTMLElement | null)?.focus();
  };
  return (
    <div role="radiogroup" aria-label={label} className={`seg ${className ?? ""}`} onKeyDown={onKey}>
      {choices.map((choice) => (
        <button
          key={choice.value}
          type="button"
          role="radio"
          aria-checked={choice.value === value}
          data-value={choice.value}
          tabIndex={choice.value === value ? 0 : -1}
          disabled={choice.disabled}
          title={choice.title}
          className="seg-item"
          onClick={() => onChange(choice.value)}
        >
          {choice.label}
        </button>
      ))}
    </div>
  );
}

/** An on / off option as a real checkbox with a drawn box. */
export function Check2({ checked, onChange, children, disabled, title }: { checked: boolean; onChange: (checked: boolean) => void; children: ReactNode; disabled?: boolean; title?: string }) {
  const id = useId();
  return (
    <label htmlFor={id} className={`chk ${disabled ? "chk-disabled" : ""}`} title={title}>
      <input id={id} type="checkbox" checked={checked && !disabled} disabled={disabled} onChange={(event) => onChange(event.target.checked)} />
      <span className="chk-box" aria-hidden>
        {checked && !disabled && <Check size={11} strokeWidth={3.2} />}
      </span>
      <span>{children}</span>
    </label>
  );
}

export type Verdict = "pass" | "flag" | "fail" | "note" | "none";

/** PASS / FLAG / FAIL / NOTE / not measured: always an icon and a word, the colour only supports them. */
export function VerdictBadge({ verdict }: { verdict: Verdict }) {
  const { t } = useLang();
  const [Icon, word] =
    verdict === "pass"
      ? [Check, "PASS"]
      : verdict === "flag"
        ? [AlertTriangle, "FLAG"]
        : verdict === "fail"
          ? [X, "FAIL"]
          : verdict === "note"
            ? [Info, t("说明", "NOTE")]
            : [Minus, t("未测", "N/M")];
  return (
    <span className={`verdict verdict-${verdict}`} title={verdict === "none" ? t("这一项没有测量，也就没有结论", "not measured, so no verdict") : undefined}>
      <Icon size={11} strokeWidth={verdict === "flag" ? 2.6 : 3} aria-hidden />
      {word}
    </span>
  );
}

/** A titled block of a rail; it can be folded, and remembers nothing: every visit starts open or closed as given. */
export function Panel({ title, aside, children, defaultOpen = true, id }: { title: string; aside?: ReactNode; children: ReactNode; defaultOpen?: boolean; id?: string }) {
  const [open, setOpen] = useState(defaultOpen);
  const bodyId = useId();
  return (
    <section className="wb-panel" id={id}>
      <h3 className="wb-panel-head">
        <button type="button" className="wb-panel-toggle" aria-expanded={open} aria-controls={bodyId} onClick={() => setOpen(!open)}>
          <ChevronDown size={12} strokeWidth={2.4} className={open ? "" : "-rotate-90"} aria-hidden />
          <span>{title}</span>
        </button>
        {aside && <span className="wb-panel-aside">{aside}</span>}
      </h3>
      <div id={bodyId} hidden={!open} className="wb-panel-body">
        {children}
      </div>
    </section>
  );
}

/** Copy a text to the clipboard; on a file:// page without clipboard access the text is selected instead, so Ctrl+C works. */
export function CopyButton({ text, label, word }: { text: string; label: string; /** what the button copies, in a word, when "copy" alone would not say it */ word?: string }) {
  const { t } = useLang();
  const [state, setState] = useState<"idle" | "copied" | "manual">("idle");
  const timer = useRef(0);
  useEffect(() => () => window.clearTimeout(timer.current), []);
  const copy = async (event: React.MouseEvent<HTMLButtonElement>) => {
    const source = event.currentTarget.closest("[data-copy-scope]")?.querySelector("[data-copy-source]");
    let ok = false;
    try {
      await navigator.clipboard.writeText(text);
      ok = true;
    } catch {
      // no clipboard permission (some file:// contexts): fall back to the old command on a selection
      if (source) {
        const range = document.createRange();
        range.selectNodeContents(source);
        const selection = window.getSelection();
        selection?.removeAllRanges();
        selection?.addRange(range);
        try {
          ok = document.execCommand("copy");
        } catch {
          ok = false;
        }
      }
    }
    setState(ok ? "copied" : "manual");
    window.clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setState("idle"), 2200);
  };
  return (
    <button type="button" className="btn btn-xs" onClick={copy} aria-label={label}>
      {state === "copied" ? <Check size={11} strokeWidth={3} aria-hidden /> : <Copy size={11} aria-hidden />}
      <span aria-live="polite">{state === "copied" ? t("已复制", "copied") : state === "manual" ? t("已选中，按 Ctrl+C", "selected: press Ctrl+C") : word ? t(`复制${word}`, `copy ${word}`) : t("复制", "copy")}</span>
    </button>
  );
}

/** A keyboard key, as it is printed on the key. */
export function Kbd({ children }: { children: ReactNode }) {
  return <kbd className="kbd">{children}</kbd>;
}

/** The colour chip of an arm. */
export function ArmChip({ arm, className }: { arm: "off" | "on"; className?: string }) {
  return <span className={`inline-block h-2 w-2 shrink-0 rounded-[1px] ${arm === "off" ? "bg-off" : "bg-on"} ${className ?? ""}`} aria-hidden />;
}
