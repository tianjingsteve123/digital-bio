/**
 * The secondary structure of the residues of a strip, as the 3D engine draws them. The engine's
 * assignment is asynchronous (it parses the structure once and shares it with its views), so the
 * strip starts as coil and takes its classes a moment later, in the same instant the cartoon appears.
 */
import { useEffect, useMemo, useState } from "react";

import { secondaryStructureByKey } from "./engine";
import type { PdbResidue, SsCode } from "./pdb";

export function useSecondaryStructure(pdb: string | null | undefined, residues: PdbResidue[]): SsCode[] {
  const [assigned, setAssigned] = useState<{ pdb: string; byKey: Map<string, SsCode> } | null>(null);
  useEffect(() => {
    if (!pdb) return;
    let alive = true;
    secondaryStructureByKey(pdb)
      .then((byKey) => {
        if (alive) setAssigned({ pdb, byKey });
      })
      .catch((error: unknown) => {
        // the strip stays coil; the view above it reports the same failure in words
        console.error("secondary structure: the engine could not assign it", error);
      });
    return () => {
      alive = false;
    };
  }, [pdb]);
  return useMemo(() => {
    const byKey = assigned && assigned.pdb === pdb ? assigned.byKey : null;
    return residues.map((residue) => byKey?.get(residue.key) ?? "C");
  }, [assigned, pdb, residues]);
}
