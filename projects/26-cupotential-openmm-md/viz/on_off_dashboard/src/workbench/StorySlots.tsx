/**
 * The 3D views the workbench lends to the STORY mode: the race for the scene that shows it, and the
 * binding site with the alchemical morph for the scene that shows that. They are the workbench's
 * own stages in their bare form (the views, the lanes or the lambda control, no heading and no
 * charts), sized to whatever box the story gives them.
 *
 * The story owns the keys while it is on screen; it reports the space bar and R of a scene whose
 * slot is filled through `onSlotKey`, which reaches the player of the stage here.
 */
import { useCallback, useMemo, useRef } from "react";
import type { ReactNode } from "react";

import { autoplayAllowed } from "@/lib/address";
import { useReducedMotion } from "@/lib/playback";
import { trajectoryOf } from "@/mol/frames";
import type { ThemeName } from "@/mol/palette";
import type { Dashboard } from "@/lib/types";

import { EdgeStage } from "./EdgeStage";
import { buildProject } from "./model";

import { RaceStage } from "./RaceStage";
import { DEFAULT_DISPLAY } from "./stage";
import type { StageApi } from "./stage";

export type SlotName = "race" | "site";

export interface StorySlots {
  /** a node per slot whose item is in the project; a slot without one says in the story which result is missing */
  slots: { race?: ReactNode; site?: ReactNode };
  onSlotKey: (slot: SlotName, key: "toggle" | "restart") => void;
}

const noop = () => undefined;

export function useStorySlots(data: Dashboard, theme: ThemeName): StorySlots {
  const project = useMemo(() => buildProject(data), [data]);
  const reduced = useReducedMotion();
  const apis = useRef<Partial<Record<SlotName, StageApi | null>>>({});
  const onRaceApi = useCallback((api: StageApi | null) => void (apis.current.race = api), []);
  const onSiteApi = useCallback((api: StageApi | null) => void (apis.current.site = api), []);
  const onSlotKey = useCallback((slot: SlotName, key: "toggle" | "restart") => {
    const api = apis.current[slot];
    if (key === "toggle") api?.toggle?.();
    else api?.restart?.();
  }, []);

  const trajectory = project.trajectory;
  const edge = project.edge;
  // the morph is shown where the protein is: the complex leg when the data has one
  const leg = edge?.legs.find((entry) => entry.id === "complex") ?? edge?.legs[0] ?? null;

  const slots = useMemo(() => {
    const common = { theme, display: DEFAULT_DISPLAY, onCapabilities: noop, onUses: noop, bare: true, autoplay: !reduced && autoplayAllowed() };
    return {
      // each stage words what it cannot draw (no frames, no structure); its clocks, lanes and lambda control still run
      race: trajectory ? <RaceStage item={trajectory} trajectory={trajectoryOf(data.frames)} playerName="story.race" onApi={onRaceApi} {...common} /> : undefined,
      site: edge && leg ? <EdgeStage edge={edge} leg={leg} playerName="story.morph" onApi={onSiteApi} {...common} /> : undefined,
    };
  }, [theme, reduced, trajectory, edge, leg, data.frames, onRaceApi, onSiteApi]);

  return { slots, onSlotKey };
}
