/**
 * What the three stages of the workbench share: the display options and how they become a view
 * state of the 3D engine, the frame every stage is laid out in, the transport bar, and the
 * interface a stage offers to the rest of the workbench (downloads, reset, keys).
 */
import { AlertTriangle, Pause, Play, RotateCcw } from "lucide-react";
import { useEffect, useRef } from "react";
import type { ReactNode } from "react";

import { useLang } from "@/i18n";
import type { Playback } from "@/lib/playback";
import { DEFAULT_VIEW_STATE } from "@/mol/api";
import type { ColorScheme, MolCapabilities, MolContact, MolViewState, ProteinRepr } from "@/mol/api";
import type { ThemeName } from "@/mol/palette";

import { ArmChip, Segmented } from "./ui";

export interface DisplayState {
  repr: ProteinRepr;
  /** "auto": what suits the selection (arm colours in the race, secondary structure elsewhere) */
  color: ColorScheme | "auto";
  pocketSticks: boolean;
  interactions: boolean;
  surface: boolean;
  labels: boolean;
  spin: boolean;
}

export const DEFAULT_DISPLAY: DisplayState = { repr: "cartoon", color: "auto", pocketSticks: true, interactions: true, surface: false, labels: false, spin: false };

/** What a stage can do for the rails: files of what it shows, a view reset, and its keys. */
export interface StageApi {
  /** PNG data URLs of the 3D views on show, each with a caption line that says what it is */
  png: () => Promise<{ name: string; dataUrl: string }[]>;
  /** PDB text of what is shown right now (the race: the current frame of each arm) */
  pdb: () => { name: string; text: string }[];
  resetView: () => void;
  /** transport keys (space, arrows, Home, End); returns true when the key was used */
  key?: (event: KeyboardEvent | React.KeyboardEvent) => boolean;
  /** play / pause and restart of the stage's player, for a mode that owns the keys itself (the story) */
  toggle?: () => void;
  restart?: () => void;
}

export interface StageCommon {
  theme: ThemeName;
  display: DisplayState;
  onApi: (api: StageApi | null) => void;
  onCapabilities: (capabilities: MolCapabilities | null) => void;
  /** what the selection can use of the display options: the rail greys out the rest */
  onUses: (uses: DisplayUses) => void;
  /** the contacts the 3D view draws between the ligand and the protein (null: none computed), for the inspector */
  onContacts?: (contacts: MolContact[] | null) => void;
  /** the 3D view ended a spin by itself (one turn) or because the reader took the view: the option is unticked */
  onSpinEnd?: () => void;
  /** opens the inspector where it is a drawer (a narrow window); the stage head offers the button */
  onInspector?: () => void;
  /** the stage without its heading, strip and charts: the views and their transport only (a slot of the story) */
  bare?: boolean;
  /** the name of the stage's player in window.__cupo, when it must differ from the workbench's */
  playerName?: string;
}

export interface DisplayUses {
  /** a protein is on show: its representation and its colouring can be chosen */
  structure: boolean;
  /** a 3D view with anything in it is on show (the ligand alone counts): it can spin, be reset and be saved. Default: `structure` */
  view?: boolean;
  pocket: boolean;
  property: boolean;
  /** the structure on show has more than one chain: the colouring "by chain" is offered */
  chains?: boolean;
  /** the selection honours the "labels" option; when it does not, the checkbox is greyed out */
  labels?: boolean;
}

/** The view state every stage starts from: the theme, the protein representation and its colouring. */
export function baseViewState(theme: ThemeName, display: DisplayState, auto: ColorScheme, uniformColor?: string): MolViewState {
  const color = display.color === "auto" ? auto : display.color;
  return {
    ...DEFAULT_VIEW_STATE,
    theme,
    protein: { repr: display.repr, color, uniformColor: color === "uniform" ? uniformColor : undefined, opacity: 1 },
    spin: display.spin,
  };
}

/** The frame of a stage: a heading with the computed sentence, then the stage's own rows. */
export function StageFrame({ overline, title, sentence, flagged, aside, bare = false, onInspector, children }: { overline: string; title: string; sentence: string; flagged?: boolean; aside?: ReactNode; bare?: boolean; onInspector?: () => void; children: ReactNode }) {
  const { t } = useLang();
  if (bare) return <div className="wb-stage-frame wb-bare">{children}</div>;
  return (
    <div className="wb-stage-frame">
      <header className="wb-stage-head">
        <div className="min-w-0 shrink-0">
          <div className="wb-stage-over">{overline}</div>
          <h2 className="wb-stage-title">{title}</h2>
        </div>
        <p className="wb-stage-sentence" data-sentence>
          {flagged && (
            <span className="mr-1.5 inline-flex translate-y-[2px]" title={t("这句话用到了带标记的数字", "this sentence rests on a flagged number")}>
              <AlertTriangle size={13} strokeWidth={2.6} style={{ color: "var(--warn-ink)" }} aria-label={t("带标记", "flagged")} />
            </span>
          )}
          {sentence}
        </p>
        {aside}
        {onInspector && (
          // only on a window too narrow for three panes: there the inspector is a drawer, and this opens it
          <button type="button" className="btn wb-inspector-open" onClick={onInspector}>
            {t("检查器", "Inspector")}
          </button>
        )}
      </header>
      {children}
    </div>
  );
}

/** The legend of the two arms, for a row of charts that all use them. */
export function ArmLegend({ children }: { children?: ReactNode }) {
  const { t } = useLang();
  return (
    <div className="wb-legend">
      <span className="inline-flex items-center gap-1.5">
        <ArmChip arm="off" /> OFF · {t("原版 OpenMM", "stock OpenMM")}
      </span>
      <span className="inline-flex items-center gap-1.5">
        <ArmChip arm="on" /> ON · cuPotential
      </span>
      {children}
    </div>
  );
}

/**
 * Play / pause, restart, a scrubber and the speed of one player. The scrubber is a native range
 * input moved straight from the frame callback; `format` writes the position beside it (seconds,
 * lambda); `marks` are positions (0..1) of ticks under the track (the lambda windows).
 */
export function Transport({
  player,
  what,
  format,
  marks = [],
  speeds = [0.5, 1, 2, 4],
  onKey,
  stepWord,
  children,
}: {
  player: Playback;
  /** what is played, for the labels of the buttons: "the race", "the lambda sweep" */
  what: string;
  format: (t: number) => string;
  marks?: number[];
  speeds?: number[];
  onKey?: (event: React.KeyboardEvent) => boolean;
  /** what the arrow keys step, in a word ("windows"); "step" when not given */
  stepWord?: string;
  children?: ReactNode;
}) {
  const { t } = useLang();
  const slider = useRef<HTMLInputElement>(null);
  const position = useRef<HTMLSpanElement>(null);
  useEffect(
    () =>
      player.onFrame((time) => {
        if (slider.current) {
          slider.current.value = String(time);
          slider.current.style.setProperty("--fill", `${player.duration > 0 ? (time / player.duration) * 100 : 0}%`);
        }
        if (position.current) position.current.textContent = format(time);
      }),
    [player, format],
  );
  return (
    <div className="wb-transport" role="group" aria-label={t(`播放控制：${what}`, `Transport: ${what}`)}>
      <div className="btn-group flex">
        <button type="button" className="btn btn-primary btn-icon" onClick={player.toggle} aria-label={player.playing ? t("暂停", "Pause") : t("播放", "Play")} title={t("空格键", "space bar")}>
          {player.playing ? <Pause size={13} aria-hidden /> : <Play size={13} aria-hidden />}
        </button>
        <button type="button" className="btn btn-icon" onClick={player.restart} aria-label={t("从头播放", "Restart")} title="Home">
          <RotateCcw size={13} aria-hidden />
        </button>
      </div>
      <div className="wb-scrub">
        <input
          ref={slider}
          type="range"
          className="slider slider-fill"
          min={0}
          max={player.duration}
          step={player.duration / 1000}
          defaultValue={0}
          aria-label={t(`位置：${what}`, `Position: ${what}`)}
          onInput={(event) => {
            player.pause();
            player.seek(Number(event.currentTarget.value));
          }}
          onKeyDown={(event) => {
            // the slider takes the same keys as the stage, so that arrows mean one thing everywhere
            if (onKey?.(event)) event.preventDefault();
          }}
        />
        {marks.length > 0 && (
          <div className="wb-scrub-marks" aria-hidden>
            {marks.map((mark) => (
              <span key={mark} style={{ left: `${mark * 100}%` }} />
            ))}
          </div>
        )}
      </div>
      <span ref={position} className="wb-transport-position num" />
      {speeds.length > 1 && (
        <Segmented
          label={t("播放速度", "Playback speed")}
          value={String(player.speed)}
          choices={speeds.map((speed) => ({ value: String(speed), label: `${speed}×` }))}
          onChange={(value) => player.setSpeed(Number(value))}
        />
      )}
      {/* what stands beside the scrubber changes its words while it plays: it has a line of its own under the controls, so the track keeps one width */}
      <div className="wb-transport-under">
        {children}
        <span className="wb-keys" aria-label={t("键盘：空格播放或暂停，左右方向键步进，Home 和 End 到两端", "Keys: space plays or pauses, the left and right arrows step, Home and End go to the ends")}>
          <kbd className="kbd">␣</kbd> {t("播放", "play")} <kbd className="kbd">←</kbd>
          <kbd className="kbd">→</kbd> {stepWord ?? t("步进", "step")} <kbd className="kbd">Home</kbd>
          <kbd className="kbd">End</kbd>
        </span>
      </div>
    </div>
  );
}

/** The usual keys of a player: space, Home, End, arrows by `step` seconds (ten times with Shift). */
export function playerKey(player: Playback, step: number): (event: KeyboardEvent | React.KeyboardEvent) => boolean {
  return (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return false;
    switch (event.key) {
      case " ":
        player.toggle();
        return true;
      case "Home":
        player.pause();
        player.seek(0);
        return true;
      case "End":
        player.pause();
        player.seek(player.duration);
        return true;
      case "ArrowRight":
      case "ArrowLeft":
        player.pause();
        player.seek(player.now() + (event.key === "ArrowRight" ? 1 : -1) * step * (event.shiftKey ? 10 : 1));
        return true;
      default:
        return false;
    }
  };
}
