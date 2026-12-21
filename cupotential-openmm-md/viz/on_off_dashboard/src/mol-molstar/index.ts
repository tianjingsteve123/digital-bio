/**
 * The Mol* engine behind src/mol/api.ts.
 *
 *   import { engine } from "./mol-molstar";
 *   const view = await engine.create(container, DEFAULT_VIEW_STATE);
 *
 * Beyond the contract this module exports what an application needs to explain the picture and
 * cannot get through MolViewHandle: the legend of each colour scheme in the colours the view
 * really paints with, and the secondary-structure assignment the cartoon is drawn from.
 */
import { PLUGIN_VERSION } from "molstar/lib/mol-plugin/version";

import type { MolEngine, MolViewHandle, MolViewState } from "../mol/api";
import { MolstarView } from "./view";

export const engine: MolEngine = {
  name: "molstar",
  version: PLUGIN_VERSION,
  create(container: HTMLElement, initial: MolViewState): Promise<MolViewHandle> {
    // The constructor throws when no WebGL context can be had; the contract wants a rejection.
    return new Promise((resolve) => resolve(new MolstarView(container, initial)));
  },
};

export { alchemicalColors, chainColor, hex, interactionLegend, legendFor, palette, sampleRamp } from "./palette";
export type { Bilingual, InteractionKind, MolLegend, Palette } from "./palette";
export { assignSecondaryStructure } from "./topology";
export type { ResidueSecondaryStructure } from "./topology";
