/**
 * Colour themes for Mol* representations, written against the tables of `Topology` so that every
 * scheme of the contract (secondary / index / property / element / uniform) is one closure over
 * typed arrays: cheap enough for Mol* to re-evaluate when a representation is rebuilt.
 */
import { InteractionsProvider } from "molstar/lib/mol-model-props/computed/interactions";
import { InteractionType } from "molstar/lib/mol-model-props/computed/interactions/common";
import { Interactions } from "molstar/lib/mol-model-props/computed/interactions/interactions";
import type { Location } from "molstar/lib/mol-model/location";
import type { Structure } from "molstar/lib/mol-model/structure";
import { Bond, StructureElement } from "molstar/lib/mol-model/structure";
import type { ColorTheme } from "molstar/lib/mol-theme/color";
import type { Color } from "molstar/lib/mol-util/color";

import type { ColorScheme, ResidueProperty } from "../mol/api";
import type { InteractionKind, Palette, Rgb } from "./palette";
import { sampleRamp } from "./palette";
import type { Topology } from "./topology";
import { SS_HELIX, SS_STRAND } from "./topology";

type LocationTheme = ColorTheme<Record<string, never>>;

/** Model atom index behind a location; -1 for anything that is not an atom or a bond. */
function atomOf(location: Location): number {
  if (StructureElement.Location.is(location)) return location.element;
  if (Bond.isLocation(location)) return location.aUnit.elements[location.aIndex];
  return -1;
}

/** Mol* compares two themes by factory, props and context hash, and recolours when they differ.
 *  All themes here share one factory, so `id` must name everything the colours depend on. */
const sharedFactory = (): LocationTheme => {
  throw new Error("the colour themes of this engine are built directly, not through a registry");
};

function theme(id: string, color: (location: Location) => Rgb, contextHash?: number): LocationTheme {
  return {
    factory: sharedFactory,
    granularity: "group",
    color: color as unknown as (location: Location, isSecondary: boolean) => Color,
    props: { id } as never,
    contextHash,
    description: id,
  };
}

export function uniformTheme(color: Rgb): LocationTheme {
  return theme(`uniform:${color}`, () => color);
}

/** Element colours with the carbons in `carbon`; `overrides` replaces the colour of single elements (the hydrogens of a tinted group). */
export function elementTheme(topology: Topology, p: Palette, carbon: Rgb, tag: string, overrides?: Record<string, Rgb>): LocationTheme {
  const perAtom = new Uint32Array(topology.atomCount);
  for (let i = 0; i < topology.atomCount; i++) {
    const symbol = topology.atomElement[i];
    perAtom[i] = overrides?.[symbol] ?? (symbol === "C" ? carbon : (p.element[symbol] ?? p.elementOther));
  }
  const overrideTag = overrides ? Object.entries(overrides).map(([symbol, color]) => `${symbol}${color}`).join(",") : "";
  return theme(`element:${tag}:${carbon}:${overrideTag}:${p.background}`, (location) => {
    const atom = atomOf(location);
    return atom < 0 ? p.neutral : perAtom[atom];
  });
}

export interface ProteinThemeOptions {
  scheme: ColorScheme;
  uniform: Rgb;
  property: ResidueProperty | undefined;
  /** bumps when the structure (and with it the property) changes */
  version: number;
}

export function proteinTheme(topology: Topology, p: Palette, options: ProteinThemeOptions): LocationTheme {
  const { scheme } = options;
  if (scheme === "uniform") return uniformTheme(options.uniform);
  if (scheme === "element") return elementTheme(topology, p, options.uniform, `protein:${options.version}`);
  const perResidue = new Uint32Array(topology.residueCount);
  // the chains of the polymer in the order they appear: the n-th wears the n-th chain colour
  const chainIndex = new Map<string, number>();
  for (let r = 0; r < topology.residueCount; r++) {
    if (scheme === "chain") {
      const chain = topology.residueChain[r];
      if (!chainIndex.has(chain)) chainIndex.set(chain, chainIndex.size);
      perResidue[r] = p.chain[(chainIndex.get(chain) as number) % p.chain.length];
    } else if (scheme === "secondary") {
      const ss = topology.residueSS[r];
      perResidue[r] = ss === SS_HELIX ? p.helix : ss === SS_STRAND ? p.strand : p.coil;
    } else if (scheme === "index") {
      const order = topology.residueOrder[r];
      perResidue[r] = order < 0 ? p.neutral : sampleRamp(p.index, order);
    } else {
      const property = options.property;
      const value = property?.values[topology.residueKey[r]];
      if (!property || value === undefined || !Number.isFinite(value)) perResidue[r] = p.neutral;
      else {
        const span = property.max - property.min;
        perResidue[r] = sampleRamp(p.property, span > 0 ? (value - property.min) / span : 0);
      }
    }
  }
  const atomResidue = topology.atomResidue;
  return theme(`${scheme}:${options.version}:${p.background}`, (location) => {
    const atom = atomOf(location);
    return atom < 0 ? p.neutral : perResidue[atomResidue[atom]];
  });
}

export const KIND_OF_TYPE: Partial<Record<InteractionType, InteractionKind>> = {
  [InteractionType.HydrogenBond]: "hydrogen-bond",
  [InteractionType.WeakHydrogenBond]: "hydrogen-bond",
  [InteractionType.HalogenBond]: "halogen-bond",
  [InteractionType.Ionic]: "ionic",
  [InteractionType.PiStacking]: "pi-stacking",
  [InteractionType.CationPi]: "cation-pi",
  [InteractionType.MetalCoordination]: "metal",
};

/** The dashed lines, coloured by what kind of contact they are. */
export function interactionTheme(structure: Structure, p: Palette): LocationTheme {
  const box = InteractionsProvider.get(structure);
  // The context hash makes Mol* rebuild the colours when the contacts were recomputed.
  return theme(
    `interaction:${p.background}`,
    (location) => {
    if (!Interactions.isLocation(location)) return p.interaction.other;
    const { unitsContacts, contacts } = location.data.interactions;
    const { unitA, unitB, indexA, indexB } = location.element;
    let type: InteractionType;
    if (unitA === unitB) {
      const links = unitsContacts.get(unitA.id);
      type = links.edgeProps.type[links.getDirectedEdgeIndex(indexA, indexB)];
    } else {
      type = contacts.edges[contacts.getEdgeIndex(indexA, unitA.id, indexB, unitB.id)].props.type;
    }
      return p.interaction[KIND_OF_TYPE[type] ?? "other"];
    },
    box.id * 31 + box.version,
  );
}
