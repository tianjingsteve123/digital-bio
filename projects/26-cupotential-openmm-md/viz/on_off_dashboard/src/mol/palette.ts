/**
 * The colours the application shares with its molecular views: the secondary-structure classes of
 * the residue strip and the sequential ramp of a per-residue property are read from the engine's
 * own palette (src/mol-molstar/palette.ts), so the strip, its legend and the 3D view cannot drift
 * apart. The page's other tokens live in src/index.css.
 */
import { hex, palette as enginePalette, sampleRamp } from "../mol-molstar";
import type { SsCode } from "./pdb";

export type ThemeName = "dark" | "light";

/** OFF and ON as plain values for a WebGL view, which cannot read a CSS variable: the same as --off / --on in src/index.css. */
export const ARM_COLOR: Record<ThemeName, { off: string; on: string }> = {
  dark: { off: "#5b8fe0", on: "#6aa800" },
  light: { off: "#3a6fc4", on: "#5b9300" },
};

/** Helix / strand / coil in the colours the cartoon is painted with. */
export function ssColors(theme: ThemeName): Record<SsCode, string> {
  const p = enginePalette(theme);
  return { H: hex(p.helix), E: hex(p.strand), C: hex(p.coil) };
}

/** A per-residue property on the engine's sequential ramp; `share` is (value - min) / (max - min). */
export function rampColor(share: number, theme: ThemeName): string {
  return hex(sampleRamp(enginePalette(theme).property, Math.max(0, Math.min(1, Number.isFinite(share) ? share : 0))));
}

/** `n` evenly spaced colours of that ramp, low to high, for a legend. */
export function rampStops(theme: ThemeName, n = 7): string[] {
  return Array.from({ length: n }, (_, i) => rampColor(i / (n - 1), theme));
}
