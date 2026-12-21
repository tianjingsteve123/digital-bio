/**
 * Small helpers for text that exists in both languages of the page (zh, en). A sentence that is
 * computed from the data is built once per language from the same numbers, so the two can never
 * disagree about a value.
 */
import type { Bi, Lang } from "@/i18n";

import { fixed } from "./format";

export type { Bi, Lang };

/** One text in both languages. */
export function bi(zh: string, en: string): Bi {
  return { zh, en };
}

/** The same text in both languages (a name, a number, a unit). */
export function same(text: string): Bi {
  return { zh: text, en: text };
}

/** Apply a function to both languages of one or more texts. */
export function biMap(build: (lang: Lang) => string): Bi {
  return { zh: build("zh"), en: build("en") };
}

/** A list in words: "a", "a and b", "a, b and c" / "a、b 和 c". */
export function listed(items: string[], lang: Lang): string {
  if (items.length <= 1) return items[0] ?? "";
  if (lang === "zh") return `${items.slice(0, -1).join("、")} 和 ${items[items.length - 1]}`.replace(/） 和 /g, "）和 ");
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** "lo–hi" for a range, "lo" when both ends print the same, "n/a" without one. */
export function rangeText(range: readonly [number, number] | null | undefined, digits = 2): string {
  if (!range) return "n/a";
  const [lo, hi] = [fixed(range[0], digits), fixed(range[1], digits)];
  return lo === hi ? lo : `${lo}–${hi}`;
}

/** Join the clauses of a sentence and close it with the full stop of the language. */
export function sentence(clauses: (string | null | undefined | false)[], lang: Lang): string {
  const parts = clauses.filter((clause): clause is string => typeof clause === "string" && clause.length > 0);
  return lang === "zh" ? `${parts.join("；")}。` : `${parts.join("; ")}.`;
}
