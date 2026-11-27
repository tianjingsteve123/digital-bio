/**
 * The application's one door to the 3D engine. Everything outside src/mol reaches molecular
 * graphics through src/mol/api.ts (the contract) and this file (the implementation behind it),
 * never through the engine's folder, so the engine can be replaced without touching the stages.
 *
 * The engine is Mol* (src/mol-molstar), used below its plugin layer. It was chosen over a 3Dmol.js
 * implementation of the same contract by pictures of the same views, then by playback, bundle
 * size and robustness; the README of the page has the comparison.
 */
import { alchemicalColors, assignSecondaryStructure, chainColor, engine, interactionLegend, legendFor } from "../mol-molstar";
import type { SsCode } from "./pdb";

/**
 * `interactionLegend(theme)`: the kinds of contact the engine looks for and the colours it dashes them in.
 * `legendFor(scheme, theme)`: what a protein colouring means, in the colours the view paints with.
 * `alchemicalColors(theme)`: the accents of the atoms that vanish and of the atoms that appear.
 * `chainColor(index, theme)`: the colour of the n-th chain under the "chain" scheme.
 */
export { alchemicalColors, chainColor, engine, interactionLegend, legendFor };

/** The engine as the page names it in its provenance line and beside the display controls. */
export const ENGINE_LABEL = `Mol* ${engine.version}`;

/**
 * Helix / strand / coil per residue key, exactly as the cartoon is drawn: the engine's own DSSP
 * assignment on the coordinates of the PDB text (it shares the parsed structure with the views),
 * so a residue strip under a view can never disagree with the ribbon above it.
 */
export async function secondaryStructureByKey(pdb: string): Promise<Map<string, SsCode>> {
  const out = new Map<string, SsCode>();
  for (const residue of await assignSecondaryStructure(pdb)) out.set(residue.key, residue.ss);
  return out;
}
