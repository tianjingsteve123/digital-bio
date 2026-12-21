/**
 * cuPotential Workbench: one page, no network; the data object is bundled in.
 *
 * The application shell and the WORKBENCH mode live in src/workbench. This file is only the glue
 * to the two modes that belong to another part of the page:
 *
 *   REPORT   <Report data frames />                       src/sections/Report.tsx
 *   STORY    <Story data frames theme slots ... />        src/demo/Story.tsx
 *
 * Both are mounted inside an error boundary, so that a result file one of them cannot draw costs
 * that mode only. The frames of demo1 are decoded for them once, the first time either opens.
 * The story gets the workbench's 3D views for its two scenes that have a slot for one (the race,
 * the binding site), and its "evidence" links open the report at the section they name.
 */
import { useCallback, useEffect, useMemo, useState } from "react";

import { Boundary } from "@/components/kit";
import raw from "@/data/results.json";
import { Story, sceneFromParam } from "@/demo/Story";
import { setAddress } from "@/lib/address";
import { decodeFrames } from "@/lib/frames";
import type { Dashboard } from "@/lib/types";
import { Report } from "@/sections/Report";
import { Shell } from "@/workbench/Shell";
import type { StorySlot } from "@/workbench/Shell";

const data = raw as unknown as Dashboard;

/** Decoded once per page, whichever mode asks first. */
let decoded: ReturnType<typeof decodeFrames> | undefined;
function frames(): ReturnType<typeof decodeFrames> {
  if (decoded === undefined) decoded = decodeFrames(data.frames);
  return decoded;
}

function ReportMode() {
  const shared = useMemo(() => frames(), []);
  return (
    <Boundary name="Report · 报告">
      <Report data={data} frames={shared} />
    </Boundary>
  );
}

/** The scene the story was last on: it comes back there (after "evidence in the report", for example), as the workbench remembers its selection. */
let rememberedScene: number | null = null;

function StoryMode({ theme, onTheme, onClose, scene: wanted, slots, onSlotKey, onEvidence }: StorySlot) {
  const shared = useMemo(() => frames(), []);
  const [scene, setSceneState] = useState(() => rememberedScene ?? sceneFromParam(wanted));
  const setScene = useCallback((next: number) => {
    rememberedScene = next;
    setSceneState(next);
    setAddress({ mode: "story", scene: String(next + 1) }, "");
  }, []);
  // the scene the story opens on is in the address as well
  useEffect(() => {
    rememberedScene = scene;
    setAddress({ mode: "story", scene: String(scene + 1) }, "");
  }, [scene]);
  return (
    <Boundary name="Story · 演示">
      <Story data={data} frames={shared} theme={theme} onTheme={onTheme} scene={scene} onScene={setScene} onClose={onClose} slots={slots} onSlotKey={onSlotKey} onEvidence={onEvidence} />
    </Boundary>
  );
}

export default function App() {
  return <Shell data={data} report={() => <ReportMode />} story={(slot) => <StoryMode {...slot} />} />;
}
