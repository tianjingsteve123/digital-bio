/**
 * Colours of the molecular view: no Mol* import, so the application can read the same numbers for
 * its legends that the engine paints with.
 *
 * A colour is a 24-bit integer 0xRRGGBB (what Mol* calls `Color`).
 */
import type { ColorScheme, MolViewState, ResidueProperty } from "../mol/api";

export type Rgb = number;
export type ThemeName = MolViewState["theme"];

export const hex = (color: Rgb): string => `#${color.toString(16).padStart(6, "0")}`;

// ---- OKLab: the ramps are interpolated here so that equal steps look equal ---------------------

const toLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const toGamma = (c: number) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

function rgbToOklab(color: Rgb): [number, number, number] {
  const r = toLinear(((color >> 16) & 255) / 255);
  const g = toLinear(((color >> 8) & 255) / 255);
  const b = toLinear((color & 255) / 255);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s, 1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s, 0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s];
}

function oklabToLinearRgb(L: number, a: number, b: number): [number, number, number] {
  const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
  const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
  const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
  return [4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s, -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s, -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s];
}

function oklabToRgb(L: number, a: number, b: number): Rgb {
  // Out of the sRGB gamut: pull the chroma in until it fits, keeping lightness and hue.
  let scale = 1;
  let rgb = oklabToLinearRgb(L, a, b);
  for (let i = 0; i < 24 && rgb.some((c) => c < -1e-4 || c > 1 + 1e-4); i++) {
    scale *= 0.94;
    rgb = oklabToLinearRgb(L, a * scale, b * scale);
  }
  const byte = (c: number) => Math.round(255 * Math.min(1, Math.max(0, toGamma(Math.min(1, Math.max(0, c))))));
  return (byte(rgb[0]) << 16) | (byte(rgb[1]) << 8) | byte(rgb[2]);
}

const RAMP_SIZE = 256;

function rampFromStops(stops: Rgb[]): Uint32Array {
  const lab = stops.map(rgbToOklab);
  const out = new Uint32Array(RAMP_SIZE);
  for (let i = 0; i < RAMP_SIZE; i++) {
    const x = (i / (RAMP_SIZE - 1)) * (lab.length - 1);
    const k = Math.min(lab.length - 2, Math.floor(x));
    const f = x - k;
    out[i] = oklabToRgb(lab[k][0] + f * (lab[k + 1][0] - lab[k][0]), lab[k][1] + f * (lab[k + 1][1] - lab[k][1]), lab[k][2] + f * (lab[k + 1][2] - lab[k][2]));
  }
  return out;
}

/** A hue sweep at one lightness and one chroma: the familiar blue-to-red "N to C" look without the
 *  bright yellow band and the dark blue end of a naive rainbow. Hue in degrees of OKLCH. */
function hueRamp(lightness: number, chroma: number, hueFrom: number, hueTo: number): Uint32Array {
  const out = new Uint32Array(RAMP_SIZE);
  for (let i = 0; i < RAMP_SIZE; i++) {
    const degrees = hueFrom + (i / (RAMP_SIZE - 1)) * (hueTo - hueFrom);
    // Yellow at the lightness of a mid blue is olive: let the lightness rise a little around it.
    const yellow = Math.exp(-(((degrees - 100) / 38) ** 2));
    const h = (degrees * Math.PI) / 180;
    const c = chroma + 0.02 * yellow;
    out[i] = oklabToRgb(lightness + 0.07 * yellow, c * Math.cos(h), c * Math.sin(h));
  }
  return out;
}

export const sampleRamp = (ramp: Uint32Array, x: number): Rgb => ramp[Math.min(RAMP_SIZE - 1, Math.max(0, Math.round(x * (RAMP_SIZE - 1))))];

// ---- the palette -------------------------------------------------------------------------------

export interface Palette {
  background: Rgb;
  ink: Rgb;
  /** silhouette lines and the tint of the ambient occlusion */
  outline: Rgb;
  helix: Rgb;
  strand: Rgb;
  coil: Rgb;
  /** residues without a value, protein carbons in the element scheme */
  neutral: Rgb;
  /** default carbon colour of a ligand */
  ligandCarbon: Rgb;
  /**
   * The two groups of an alchemical ligand that come and go wear accents of their own (carbon, and
   * a lighter tint for their hydrogens), so the change reads at a glance and at half opacity:
   * `appears` for the atoms only end state B has, `vanishes` for those only A has.
   */
  appears: { carbon: Rgb; hydrogen: Rgb };
  vanishes: { carbon: Rgb; hydrogen: Rgb };
  /**
   * One colour per chain of the polymer, in the order the chains appear; taken round again after
   * the last. None of them is the blue of OFF or the green of ON: on this page those two colours
   * mean an arm. Every pair of them is told apart with any colour vision (checked with the
   * validator of the page's chart rules, all pairs, both themes); the chains are also named by
   * letter in the strip and in the labels, so identity never rests on the colour alone.
   */
  chain: Rgb[];
  highlight: Rgb;
  pocketSurface: Rgb;
  element: Record<string, Rgb>;
  elementOther: Rgb;
  /** N terminus -> C terminus */
  index: Uint32Array;
  /** low -> high, lightness rises monotonically */
  property: Uint32Array;
  interaction: Record<InteractionKind, Rgb>;
}

export type InteractionKind = "hydrogen-bond" | "halogen-bond" | "ionic" | "pi-stacking" | "cation-pi" | "metal" | "other";

const DARK: Palette = {
  background: 0x0b0d0c,
  ink: 0xeef0ea,
  outline: 0x000000,
  helix: 0xd4705f,
  strand: 0xe2b44c,
  coil: 0xa9afa6,
  neutral: 0x9aa39b,
  ligandCarbon: 0x4fc3d9,
  appears: { carbon: 0xf06fc8, hydrogen: 0xffc4ea },
  vanishes: { carbon: 0xff9a3d, hydrogen: 0xffd6ad },
  chain: [0xe9a23b, 0xa58ee6, 0x45c7c1, 0xd9667f],
  highlight: 0xffd24a,
  pocketSurface: 0xc9d2c4,
  element: { H: 0xe9ece5, N: 0x4f7df0, O: 0xee4b3f, S: 0xe8c832, P: 0xee8f2e, F: 0x8fdc8f, CL: 0x3fc455, BR: 0xb5613a, I: 0x9a6ad6 },
  elementOther: 0xd08fb4,
  index: hueRamp(0.74, 0.125, 262, 28),
  property: rampFromStops([0x31508f, 0x2a8a8e, 0x6cc068, 0xf3e34f]),
  // the dashed-line conventions a Maestro user knows: hydrogen bond yellow, halogen bond purple,
  // salt bridge pink, pi-pi blue, cation-pi green
  interaction: { "hydrogen-bond": 0xf2d94a, "halogen-bond": 0xb88cf0, ionic: 0xf283b6, "pi-stacking": 0x5fb4f0, "cation-pi": 0x62d18b, metal: 0xc7ccd4, other: 0x9aa39b },
};

const LIGHT: Palette = {
  background: 0xfbfaf6,
  ink: 0x14181a,
  outline: 0x2a2f31,
  helix: 0xc85a4a,
  strand: 0xd49b26,
  coil: 0x8f958c,
  neutral: 0x8a918a,
  ligandCarbon: 0x1f9db3,
  appears: { carbon: 0xc22e9b, hydrogen: 0xe79acf },
  vanishes: { carbon: 0xd9710a, hydrogen: 0xeeb276 },
  chain: [0xc47f12, 0x7a5fcf, 0x1f9d94, 0xb23a55],
  highlight: 0xe08a00,
  pocketSurface: 0x8a968a,
  element: { H: 0xd4d8d0, N: 0x2f5fd6, O: 0xdc382d, S: 0xcfa60f, P: 0xdc7a1a, F: 0x4fb04f, CL: 0x23a23a, BR: 0x9a4a26, I: 0x7a4ab8 },
  elementOther: 0xb56a94,
  index: hueRamp(0.66, 0.135, 262, 28),
  property: rampFromStops([0x2c4a8a, 0x23838a, 0x58ad55, 0xe6cf22]),
  interaction: { "hydrogen-bond": 0xc79a00, "halogen-bond": 0x8a55d6, ionic: 0xd9488f, "pi-stacking": 0x2a86d6, "cation-pi": 0x2fa35f, metal: 0x7d848c, other: 0x8a918a },
};

export const palette = (theme: ThemeName): Palette => (theme === "light" ? LIGHT : DARK);

// ---- CSS colour -> Rgb --------------------------------------------------------------------------

let scratch: CanvasRenderingContext2D | null | undefined;

/** Any CSS colour the browser understands; `fallback` when it does not parse. */
export function parseCssColor(css: string | undefined, fallback: Rgb): Rgb {
  if (!css) return fallback;
  const text = css.trim();
  let match = /^#([0-9a-f]{6})$/i.exec(text);
  if (match) return Number.parseInt(match[1], 16);
  match = /^#([0-9a-f])([0-9a-f])([0-9a-f])$/i.exec(text);
  if (match) return Number.parseInt(match[1] + match[1] + match[2] + match[2] + match[3] + match[3], 16);
  match = /^rgba?\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)/i.exec(text);
  if (match) return (Math.min(255, +match[1]) << 16) | (Math.min(255, +match[2]) << 8) | Math.min(255, +match[3]);
  if (scratch === undefined) scratch = typeof document === "undefined" ? null : document.createElement("canvas").getContext("2d");
  if (!scratch) return fallback;
  // The 2D context normalises every valid colour to #rrggbb (or rgba()) and ignores an invalid one.
  scratch.fillStyle = "#010203";
  scratch.fillStyle = text;
  const normal = String(scratch.fillStyle);
  if (normal === "#010203" && text !== "#010203") return fallback;
  return normal.startsWith("#") || normal.startsWith("rgb") ? parseCssColor(normal, fallback) : fallback;
}

// ---- legends ------------------------------------------------------------------------------------

export interface Bilingual {
  zh: string;
  en: string;
}

export type MolLegend =
  | { kind: "swatches"; items: { label: Bilingual; color: string }[] }
  | { kind: "ramp"; label: Bilingual; unit: string; min: number | null; max: number | null; lowLabel: Bilingual; highLabel: Bilingual; stops: string[]; noValue?: { label: Bilingual; color: string } };

const stopsOf = (ramp: Uint32Array, n = 9): string[] => Array.from({ length: n }, (_, i) => hex(sampleRamp(ramp, i / (n - 1))));

/** What the protein colours mean, in the colours the view really uses. */
export function legendFor(scheme: ColorScheme, theme: ThemeName, options: { uniformColor?: string; residueProperty?: ResidueProperty } = {}): MolLegend {
  const p = palette(theme);
  switch (scheme) {
    case "secondary":
      return {
        kind: "swatches",
        items: [
          { label: { zh: "螺旋", en: "helix" }, color: hex(p.helix) },
          { label: { zh: "β 链", en: "strand" }, color: hex(p.strand) },
          { label: { zh: "环区", en: "loop" }, color: hex(p.coil) },
        ],
      };
    case "index":
      return { kind: "ramp", label: { zh: "残基序号", en: "residue index" }, unit: "", min: null, max: null, lowLabel: { zh: "N 端", en: "N terminus" }, highLabel: { zh: "C 端", en: "C terminus" }, stops: stopsOf(p.index) };
    case "property": {
      const property = options.residueProperty;
      return {
        kind: "ramp",
        label: { zh: property?.label ?? "残基属性", en: property?.label ?? "residue property" },
        unit: property?.unit ?? "",
        min: property?.min ?? null,
        max: property?.max ?? null,
        lowLabel: { zh: "低", en: "low" },
        highLabel: { zh: "高", en: "high" },
        stops: stopsOf(p.property),
        noValue: { label: { zh: "无数据", en: "no value" }, color: hex(p.neutral) },
      };
    }
    case "element":
      return {
        kind: "swatches",
        items: [
          { label: { zh: "碳", en: "C" }, color: hex(parseCssColor(options.uniformColor, p.neutral)) },
          { label: { zh: "氮", en: "N" }, color: hex(p.element.N) },
          { label: { zh: "氧", en: "O" }, color: hex(p.element.O) },
          { label: { zh: "硫", en: "S" }, color: hex(p.element.S) },
          { label: { zh: "氯", en: "Cl" }, color: hex(p.element.CL) },
          { label: { zh: "氢", en: "H" }, color: hex(p.element.H) },
        ],
      };
    case "uniform":
      return { kind: "swatches", items: [{ label: { zh: "蛋白", en: "protein" }, color: hex(parseCssColor(options.uniformColor, p.neutral)) }] };
    case "chain":
      return { kind: "swatches", items: p.chain.map((color, index) => ({ label: { zh: `第 ${index + 1} 条链`, en: `chain ${index + 1}` }, color: hex(color) })) };
  }
}

/** The colour of the n-th chain of a polymer (0-based) under the "chain" scheme, as the view paints it. */
export function chainColor(index: number, theme: ThemeName): string {
  const colors = palette(theme).chain;
  return hex(colors[((index % colors.length) + colors.length) % colors.length]);
}

/** The accents of the alchemical groups, as the view paints their carbons: for a legend beside the view. */
export function alchemicalColors(theme: ThemeName): { appears: string; vanishes: string; core: string } {
  const p = palette(theme);
  return { appears: hex(p.appears.carbon), vanishes: hex(p.vanishes.carbon), core: hex(p.ligandCarbon) };
}

/** The dashed lines of `showInteractions`. */
export function interactionLegend(theme: ThemeName): { kind: InteractionKind; label: Bilingual; color: string }[] {
  const p = palette(theme);
  return [
    { kind: "hydrogen-bond", label: { zh: "氢键", en: "hydrogen bond" }, color: hex(p.interaction["hydrogen-bond"]) },
    { kind: "halogen-bond", label: { zh: "卤键", en: "halogen bond" }, color: hex(p.interaction["halogen-bond"]) },
    { kind: "ionic", label: { zh: "盐桥", en: "salt bridge" }, color: hex(p.interaction.ionic) },
    { kind: "pi-stacking", label: { zh: "π-π 堆积", en: "pi-pi stacking" }, color: hex(p.interaction["pi-stacking"]) },
    { kind: "cation-pi", label: { zh: "阳离子-π", en: "cation-pi" }, color: hex(p.interaction["cation-pi"]) },
  ];
}
