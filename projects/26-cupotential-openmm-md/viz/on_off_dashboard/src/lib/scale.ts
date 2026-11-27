/** Linear and logarithmic scales with round ticks: the small part of a chart library this page needs. */

export interface Scale {
  (value: number): number;
  domain: [number, number];
  range: [number, number];
  invert: (pixel: number) => number;
  ticks: number[];
}

/** Round tick values covering [min, max] in about `count` steps (1, 2, 2.5 or 5 times a power of ten). */
export function niceTicks(min: number, max: number, count = 5): number[] {
  if (!(max > min)) return [min];
  const raw = (max - min) / Math.max(1, count);
  const power = 10 ** Math.floor(Math.log10(raw));
  // the round step whose tick count comes closest to the request, never fewer than two ticks
  const countFor = (s: number) => Math.floor(max / s + 1e-9) - Math.ceil(min / s - 1e-9) + 1;
  const candidates = [0.5, 1, 2, 2.5, 5, 10].map((m) => m * power).filter((s) => countFor(s) >= 2);
  const step = candidates.sort((a, b) => Math.abs(countFor(a) - count - 1) - Math.abs(countFor(b) - count - 1))[0] ?? raw;
  const first = Math.ceil(min / step - 1e-9) * step;
  const ticks: number[] = [];
  for (let v = first; v <= max + step * 1e-9; v += step) ticks.push(+v.toPrecision(12));
  return ticks;
}

/** A linear scale; with `nice` the domain is widened to the surrounding round ticks. */
export function linear(domain: [number, number], range: [number, number], count = 5, nice = true): Scale {
  let [d0, d1] = domain;
  if (d0 === d1) {
    const pad = Math.abs(d0) * 0.05 || 1;
    d0 -= pad;
    d1 += pad;
  }
  if (nice) {
    const step = niceTicks(d0, d1, count);
    const delta = step.length > 1 ? step[1] - step[0] : d1 - d0;
    d0 = Math.floor(d0 / delta + 1e-9) * delta;
    d1 = Math.ceil(d1 / delta - 1e-9) * delta;
  }
  const [r0, r1] = range;
  const scale = ((v: number) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0)) as Scale;
  scale.domain = [d0, d1];
  scale.range = range;
  scale.invert = (p) => d0 + ((p - r0) / (r1 - r0)) * (d1 - d0);
  scale.ticks = niceTicks(d0, d1, count);
  return scale;
}

/** A base-10 logarithmic scale. Ticks are the densest of five round sets that leaves about 84 px per label. */
export function log(domain: [number, number], range: [number, number], pad = 0.08): Scale {
  const lo = Math.log10(Math.max(domain[0], 1e-300));
  const hi = Math.log10(Math.max(domain[1], 1e-300));
  const span = hi - lo || 1;
  const d0 = lo - span * pad;
  const d1 = hi + span * pad;
  const [r0, r1] = range;
  const scale = ((v: number) => r0 + ((Math.log10(v) - d0) / (d1 - d0)) * (r1 - r0)) as Scale;
  scale.domain = [10 ** d0, 10 ** d1];
  scale.range = range;
  scale.invert = (p) => 10 ** (d0 + ((p - r0) / (r1 - r0)) * (d1 - d0));
  const room = Math.max(2, Math.floor(Math.abs(r1 - r0) / 84));
  const ticksFor = (mantissas: number[]): number[] => {
    const ticks: number[] = [];
    for (let e = Math.floor(d0); e <= Math.ceil(d1); e++) {
      for (const m of mantissas) {
        const v = m * 10 ** e;
        if (Math.log10(v) >= d0 && Math.log10(v) <= d1) ticks.push(+v.toPrecision(12));
      }
    }
    return ticks;
  };
  const sets = [[1, 1.5, 2, 3, 4, 5, 6, 8], [1, 2, 3, 5], [1, 2, 5], [1, 3], [1]].map(ticksFor);
  // a domain much narrower than a decade holds fewer than two of those round values: it gets evenly spaced round ticks instead
  const narrow = () => niceTicks(10 ** d0, 10 ** d1, Math.min(room, 4)).filter((v) => v > 0);
  scale.ticks = sets.find((ticks) => ticks.length >= 2 && ticks.length <= room) ?? sets.findLast((ticks) => ticks.length >= 2) ?? (narrow().length >= 2 ? narrow() : sets[0]);
  return scale;
}

/** Number of decimals that prints every tick of an evenly spaced list exactly (0.25 steps need two). */
export function tickDecimals(ticks: readonly number[]): number {
  if (ticks.length < 2) return 0;
  const step = Math.abs(ticks[1] - ticks[0]);
  let decimals = 0;
  while (decimals < 6 && Math.abs(step * 10 ** decimals - Math.round(step * 10 ** decimals)) > 1e-9) decimals++;
  return decimals;
}

/** [min, max] of the finite values, or null when there are none. */
export function extent(values: readonly (number | null | undefined)[]): [number, number] | null {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (typeof v === "number" && Number.isFinite(v)) {
      if (v < lo) lo = v;
      if (v > hi) hi = v;
    }
  }
  return lo <= hi ? [lo, hi] : null;
}

/** Median of the finite values, or null when there are none. */
export function median(values: readonly (number | null | undefined)[]): number | null {
  const sorted = values.filter((v): v is number => typeof v === "number" && Number.isFinite(v)).sort((a, b) => a - b);
  if (!sorted.length) return null;
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * A range that a few wild values cannot flatten. It is centred on `center` (for a convergence
 * plot: the final estimate; the median of the values when there is none) and reaches as far as
 * the larger of `reach` (for example four standard errors of the final estimate) and three times
 * the median distance of the values from the centre. Values outside it are meant to be marked at
 * the edge of the plot, never to stretch the axis. null when there is nothing to centre on.
 */
export function robustDomain(values: readonly (number | null | undefined)[], center: number | null | undefined, reach: number | null | undefined): [number, number] | null {
  const mid = typeof center === "number" && Number.isFinite(center) ? center : median(values);
  if (mid === null) return null;
  const typical = median(values.map((v) => (typeof v === "number" && Number.isFinite(v) ? Math.abs(v - mid) : null))) ?? 0;
  const half = Math.max(typeof reach === "number" && Number.isFinite(reach) ? reach : 0, 3 * typical) || Math.abs(mid) * 0.05 || 1;
  return [mid - half, mid + half];
}

/** Index of the entry of `xs` nearest to `x` (-1 for an empty list). */
export function nearestIndex(xs: readonly (number | null | undefined)[], x: number): number {
  let best = -1;
  let bestDistance = Infinity;
  for (let i = 0; i < xs.length; i++) {
    const v = xs[i];
    if (typeof v !== "number" || !Number.isFinite(v)) continue;
    const distance = Math.abs(v - x);
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best;
}
