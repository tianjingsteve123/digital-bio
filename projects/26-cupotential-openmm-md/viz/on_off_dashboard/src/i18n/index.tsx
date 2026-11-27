/**
 * Two languages without a key table: every call site carries both strings.
 *
 *   const { t, lang } = useLang();
 *   <h2>{t("吞吐", "Throughput")}</h2>
 *
 * Code outside React (computed sentences in lib/) returns a Bi and the component picks:
 *
 *   const verdict: Bi = { zh: `快 ${x} 倍`, en: `${x} times faster` };
 *   <p>{pick(verdict, lang)}</p>
 *
 * FROZEN while the page is being built in parallel: several owners import it, none edits it.
 * The choice is remembered per browser (localStorage, optional) and mirrored to <html lang>.
 */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import type { ReactNode } from "react";

export type Lang = "zh" | "en";

/** One sentence in both languages. */
export interface Bi {
  zh: string;
  en: string;
}

export function pick(text: Bi, lang: Lang): string {
  return lang === "zh" ? text.zh : text.en;
}

interface LangContextValue {
  lang: Lang;
  setLang: (lang: Lang) => void;
  /** the string of the current language */
  t: (zh: string, en: string) => string;
}

const STORAGE_KEY = "cupo-workbench-lang";

function initialLang(): Lang {
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored === "zh" || stored === "en") return stored;
  } catch {
    /* storage can be blocked (private window, file:// policies): fall through */
  }
  const preferred = typeof navigator !== "undefined" ? navigator.language : "";
  return preferred.toLowerCase().startsWith("zh") ? "zh" : "en";
}

const LangContext = createContext<LangContextValue>({
  lang: "en",
  setLang: () => undefined,
  t: (_zh, en) => en,
});

export function LangProvider({ children }: { children: ReactNode }) {
  const [lang, setLangState] = useState<Lang>(initialLang);

  const setLang = useCallback((next: Lang) => {
    setLangState(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
    } catch {
      /* not remembered, still switched */
    }
  }, []);

  useEffect(() => {
    document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  }, [lang]);

  const value = useMemo<LangContextValue>(
    () => ({ lang, setLang, t: (zh, en) => (lang === "zh" ? zh : en) }),
    [lang, setLang],
  );
  return <LangContext.Provider value={value}>{children}</LangContext.Provider>;
}

export function useLang(): LangContextValue {
  return useContext(LangContext);
}
