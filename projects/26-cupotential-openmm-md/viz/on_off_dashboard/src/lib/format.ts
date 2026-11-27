/** Number formatting. Every formatter returns "n/a" for a missing value: the page never prints NaN. */
import type { Num } from "./types";

export const NA = "n/a";
const MINUS = "\u2212";

/** True for a finite number (null, undefined and NaN are "missing"). */
export function isNum(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value);
}

/** The finite numbers of a list, in order; anything that is not a list gives an empty one. */
export function finite(values: unknown): number[] {
  return Array.isArray(values) ? values.filter(isNum) : [];
}

/** Fixed decimals with thousands separators and a typographic minus: 1234.5 -> "1,234.5". */
export function fixed(value: Num, digits = 1): string {
  if (!isNum(value)) return NA;
  const text = Math.abs(value).toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });
  return (value < 0 && Number(text.replace(/,/g, "")) !== 0 ? MINUS : "") + text;
}

/** Like fixed(), with an explicit sign: "+0.07", "−0.30". */
export function signed(value: Num, digits = 2): string {
  if (!isNum(value)) return NA;
  return (value > 0 ? "+" : "") + fixed(value, digits);
}

/** Throughput: enough decimals to tell neighbours apart at any magnitude. */
export function nsPerDay(value: Num): string {
  if (!isNum(value)) return NA;
  return fixed(value, value >= 1000 ? 0 : value >= 100 ? 1 : 2);
}

/** A ratio such as a speedup: 1.2345 -> "1.23×". */
export function times(value: Num, digits = 2): string {
  return isNum(value) ? `${fixed(value, digits)}\u00d7` : NA;
}

/** Scientific notation for relative errors: 0.0000243 -> "2.4e-5". */
export function sci(value: Num, digits = 1): string {
  if (!isNum(value)) return NA;
  if (value === 0) return "0";
  const [mantissa, exponent] = value.toExponential(digits).split("e");
  return `${mantissa}e${Number(exponent) < 0 ? "-" : ""}${Math.abs(Number(exponent))}`;
}

/** An integer with thousands separators: 71229 -> "71,229". */
export function int(value: Num): string {
  return isNum(value) ? Math.round(value).toLocaleString("en-US") : NA;
}

/** A value with its unit, or "n/a" without the unit when the value is missing. */
export function withUnit(text: string, unit: string): string {
  return text === NA ? NA : `${text}\u00a0${unit}`;
}

/** Atom counts on an axis: 3183 -> "3.2k", 409000 -> "409k". */
export function compactAtoms(value: number): string {
  if (value >= 1e6) return `${+(value / 1e6).toFixed(1)}M`;
  if (value >= 1e4) return `${Math.round(value / 1e3)}k`;
  if (value >= 1e3) return `${+(value / 1e3).toFixed(1)}k`;
  return String(value);
}

/** A wall time: seconds below two minutes, then minutes, then hours: 1.5 -> "1.50 s", 30 -> "30.0 s", 600 -> "10.0 min". */
export function duration(seconds: Num): string {
  if (!isNum(seconds)) return NA;
  const size = Math.abs(seconds);
  if (size < 10) return `${fixed(seconds, 2)} s`;
  if (size < 120) return `${fixed(seconds, 1)} s`;
  if (size < 7200) return `${fixed(seconds / 60, 1)} min`;
  return `${fixed(seconds / 3600, 1)} h`;
}

/** A simulated length: picoseconds below one nanosecond, then nanoseconds: 500 -> "500 ps", 2500 -> "2.5 ns". */
export function simLength(ps: Num): string {
  if (!isNum(ps)) return NA;
  return Math.abs(ps) < 1000 ? `${(+ps.toPrecision(3)).toLocaleString("en-US")} ps` : `${(+(ps / 1000).toPrecision(3)).toLocaleString("en-US")} ns`;
}

/** yes / no / n/a for a flag that can be missing. */
export function yesNo(value: boolean | null | undefined): string {
  return value === true ? "yes" : value === false ? "no" : NA;
}

/** "CH₃", "H": the formula of a group of atoms, carbon first, hydrogen second, the rest by letter. */
export function formula(elements: string[]): string {
  const count = new Map<string, number>();
  for (const element of elements) count.set(element, (count.get(element) ?? 0) + 1);
  const rank = (element: string) => (element === "C" ? "0" : element === "H" ? "1" : `2${element}`);
  const subscript = (value: number) => String(value).replace(/\d/g, (digit) => "₀₁₂₃₄₅₆₇₈₉"[Number(digit)]);
  return [...count.entries()]
    .sort((a, b) => rank(a[0]).localeCompare(rank(b[0])))
    .map(([element, n]) => `${element}${n > 1 ? subscript(n) : ""}`)
    .join("");
}
