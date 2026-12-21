/**
 * Playback: the one clock behind every animated piece of the live demo.
 *
 * A player has a position `t` in seconds (viewing time at speed 1) between 0 and its duration.
 * While it plays, requestAnimationFrame advances t by the elapsed real time times the speed and
 * calls the frame listeners, which draw straight into a canvas or set SVG attributes: React
 * state changes only when playing / ended / speed change, so sixty frames a second cost no
 * render. Everything a listener shows is a pure function of t, so pausing, seeking, restarting
 * and a reduced-motion start at the end state all give exactly the picture playing would give.
 *
 * Every player is also reachable as window.__cupo[name] (seek, play, pause, duration, t): that
 * is how the page is driven when its animations are checked frame by frame.
 *
 * A player never runs unseen: when the document is hidden (another tab in front, a minimised
 * window) every playing player pauses, and it does not start again by itself. A player that asks
 * to be remembered (`remember`) keeps its position while its stage is away and starts by itself at
 * most once per page load: coming back to a selection never replays what was already shown.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

export interface Playback {
  duration: number;
  playing: boolean;
  /** t has reached the duration */
  ended: boolean;
  speed: number;
  /** the current position; read it inside frame listeners, not during render */
  now: () => number;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  restart: () => void;
  seek: (t: number) => void;
  setSpeed: (speed: number) => void;
  /** call `listener(t)` on every frame and on every seek; it is called once at once. Returns the unsubscribe. */
  onFrame: (listener: (t: number) => void) => () => void;
  /**
   * Start by itself, if this player may (`autoplay`, no reduced motion) and, when it is remembered,
   * has not done so before on this page. A stage calls it once what it animates is on screen.
   */
  autostart: () => void;
}

interface Remote {
  seek: (t: number) => void;
  play: () => void;
  pause: () => void;
  toggle: () => void;
  duration: number;
  t: () => number;
}

declare global {
  interface Window {
    __cupo?: Record<string, Remote>;
  }
}

const PAUSE_ALL = "cupo-pause-all";

/** The position of every remembered player by name, kept while its component is unmounted. */
const positions = new Map<string, number>();
/** The remembered players that have started by themselves on this page: once is enough. */
const autostarted = new Set<string>();

/** Pause every player on the page (the presenter does this when it opens and closes). */
export function pauseAllPlayers(): void {
  window.dispatchEvent(new Event(PAUSE_ALL));
}

/** True when the reader asked the system for reduced motion. */
export function useReducedMotion(): boolean {
  const [reduced, setReduced] = useState(() => typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  useEffect(() => {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReduced(query.matches);
    query.addEventListener("change", update);
    return () => query.removeEventListener("change", update);
  }, []);
  return reduced;
}

/**
 * A player of `duration` seconds. With reduced motion it starts at its end state and never
 * starts by itself; `autoplay` starts it when it mounts otherwise.
 */
export function usePlayback(
  duration: number,
  options: {
    name: string;
    autoplay?: boolean;
    loop?: boolean;
    startAtEnd?: boolean;
    /** keep the position while the component is away, and start by itself at most once per page load */
    remember?: boolean;
    /** do not start at mount: the owner calls autostart() once what is animated is on screen */
    deferred?: boolean;
  },
): Playback {
  const { name, autoplay = false, loop = false, remember = false, deferred = false } = options;
  // `startAtEnd`: the piece opens on its finished picture and plays only when asked (a scene whose subject is the result)
  const reduced = useReducedMotion() || options.startAtEnd === true;
  const t = useRef(reduced ? duration : remember ? Math.min(duration, positions.get(name) ?? 0) : 0);
  const listeners = useRef(new Set<(t: number) => void>());
  const frame = useRef(0);
  const last = useRef(0);
  const speedRef = useRef(1);
  const playingRef = useRef(false);
  const durationRef = useRef(duration);
  const [playing, setPlaying] = useState(false);
  const [ended, setEnded] = useState(reduced);
  const [speed, setSpeedState] = useState(1);

  const emit = useCallback(() => {
    if (remember) positions.set(name, t.current);
    for (const listener of listeners.current) listener(t.current);
  }, [remember, name]);

  const stop = useCallback(() => {
    cancelAnimationFrame(frame.current);
    playingRef.current = false;
    setPlaying(false);
  }, []);

  // the frame callback re-arms itself through this ref, so that it never has to name itself
  const tickRef = useRef<(time: number) => void>(() => {});
  const tick = useCallback(
    (time: number) => {
      // a long gap (a background tab, a stalled frame) must not make the clock jump
      const dt = Math.min(0.1, Math.max(0, (time - last.current) / 1000));
      last.current = time;
      t.current += dt * speedRef.current;
      if (t.current >= durationRef.current) {
        if (loop) t.current %= durationRef.current;
        else {
          t.current = durationRef.current;
          emit();
          setEnded(true);
          stop();
          return;
        }
      }
      emit();
      frame.current = requestAnimationFrame((next) => tickRef.current(next));
    },
    [emit, loop, stop],
  );
  useEffect(() => {
    tickRef.current = tick;
  }, [tick]);

  const play = useCallback(() => {
    if (playingRef.current) return;
    if (t.current >= durationRef.current) t.current = 0;
    setEnded(false);
    playingRef.current = true;
    setPlaying(true);
    last.current = performance.now();
    frame.current = requestAnimationFrame((next) => tickRef.current(next));
  }, []);

  const seek = useCallback(
    (value: number) => {
      t.current = Math.max(0, Math.min(durationRef.current, value));
      setEnded(t.current >= durationRef.current);
      emit();
    },
    [emit],
  );

  const restart = useCallback(() => {
    seek(0);
    play();
  }, [seek, play]);

  const setSpeed = useCallback((value: number) => {
    speedRef.current = value;
    setSpeedState(value);
  }, []);

  // a new duration (another data set, another ensemble) keeps the relative position
  useEffect(() => {
    const share = durationRef.current > 0 ? t.current / durationRef.current : 0;
    durationRef.current = duration;
    t.current = Math.min(duration, share * duration);
    emit();
  }, [duration, emit]);

  const autostart = useCallback(() => {
    if (!autoplay || reduced || playingRef.current) return;
    if (remember) {
      // once per page load, and only from the start: a position the reader left is not played over
      if (autostarted.has(name) || t.current > 1e-9) return;
      autostarted.add(name);
    }
    if (document.visibilityState === "hidden") return;
    play();
  }, [autoplay, reduced, remember, name, play]);

  useEffect(() => {
    if (!deferred) autostart();
    const pause = () => stop();
    // nothing plays unseen: a hidden document pauses the player, and it stays paused
    const onVisibility = () => {
      if (document.visibilityState === "hidden") stop();
    };
    window.addEventListener(PAUSE_ALL, pause);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener(PAUSE_ALL, pause);
      document.removeEventListener("visibilitychange", onVisibility);
      cancelAnimationFrame(frame.current);
      playingRef.current = false;
    };
    // mount and unmount only: autoplay is a property of the place a player sits in
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const registry = (window.__cupo ??= {});
    const remote: Remote = { seek, play, pause: stop, toggle: () => (playingRef.current ? stop() : play()), duration, t: () => t.current };
    registry[name] = remote;
    return () => {
      if (registry[name] === remote) delete registry[name];
    };
  }, [name, seek, play, stop, duration]);

  const onFrame = useCallback((listener: (t: number) => void) => {
    listeners.current.add(listener);
    listener(t.current);
    return () => {
      listeners.current.delete(listener);
    };
  }, []);

  return useMemo(
    () => ({
      duration,
      playing,
      ended,
      speed,
      now: () => t.current,
      play,
      pause: stop,
      toggle: () => (playingRef.current ? stop() : play()),
      restart,
      seek,
      setSpeed,
      onFrame,
      autostart,
    }),
    [duration, playing, ended, speed, play, stop, restart, seek, setSpeed, onFrame, autostart],
  );
}
