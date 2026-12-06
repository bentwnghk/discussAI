"use client";

import {
  createContext,
  useCallback,
  useContext,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Headphones } from "lucide-react";
import { Card } from "@/components/ui/card";
import { estimateSegments } from "@/lib/worksheet/practice";

interface AudioContextValue {
  /** False when there is no audio or it failed to load. */
  available: boolean;
  /** Index of the transcript turn being played on its own, or null. */
  playingTurn: number | null;
  playTurn: (turn: number) => void;
  stop: () => void;
}

const AudioContext = createContext<AudioContextValue | null>(null);

export function useTurnAudio(): AudioContextValue {
  const value = useContext(AudioContext);
  if (!value) throw new Error("useTurnAudio needs an AudioProvider");
  return value;
}

/** The turns are not timed, so each is placed by its share of the text; a little slack covers the guess. */
const LEAD_IN = 0.4;
const TRAIL = 0.7;

export function AudioProvider({
  src,
  items,
  children,
}: {
  src: string | null;
  items: { text: string }[];
  children: ReactNode;
}) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const stopAt = useRef<number | null>(null);
  const [duration, setDuration] = useState(0);
  const [failed, setFailed] = useState(false);
  const [playingTurn, setPlayingTurn] = useState<number | null>(null);

  const segments = useMemo(() => estimateSegments(items, duration), [items, duration]);
  const available = !!src && !failed;

  const stop = useCallback(() => {
    stopAt.current = null;
    setPlayingTurn(null);
    audioRef.current?.pause();
  }, []);

  const playTurn = useCallback(
    (turn: number) => {
      const audio = audioRef.current;
      const segment = segments[turn];
      if (!audio || !segment || duration <= 0) return;
      audio.currentTime = Math.max(0, segment.start - LEAD_IN);
      stopAt.current = Math.min(duration, segment.end + TRAIL);
      setPlayingTurn(turn);
      audio.play().catch(() => {
        stopAt.current = null;
        setPlayingTurn(null);
      });
    },
    [segments, duration]
  );

  const value = useMemo(
    () => ({ available: available && duration > 0, playingTurn, playTurn, stop }),
    [available, duration, playingTurn, playTurn, stop]
  );

  return (
    <AudioContext.Provider value={value}>
      {src && (
        <div className="sticky top-16 z-40 -mx-4 px-4 pb-2 pt-1 backdrop-blur sm:mx-0 sm:px-0">
          <Card size="sm" className="px-3">
            <div className="flex items-center gap-3">
              <span className="flex size-9 shrink-0 items-center justify-center rounded-full bg-sky-100 text-sky-700 dark:bg-sky-950 dark:text-sky-300">
                <Headphones className="size-5" />
              </span>
              {failed ? (
                <p className="text-sm text-muted-foreground">
                  The audio could not be loaded. It may have expired.
                </p>
              ) : (
                <audio
                  ref={audioRef}
                  controls
                  preload="metadata"
                  src={src}
                  className="h-9 w-full"
                  onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
                  onDurationChange={(e) => {
                    const next = e.currentTarget.duration;
                    if (Number.isFinite(next)) setDuration(next);
                  }}
                  onError={() => setFailed(true)}
                  onTimeUpdate={(e) => {
                    const limit = stopAt.current;
                    if (limit !== null && e.currentTarget.currentTime >= limit) stop();
                  }}
                  onPause={() => setPlayingTurn(null)}
                  onEnded={() => setPlayingTurn(null)}
                />
              )}
            </div>
          </Card>
        </div>
      )}
      {children}
    </AudioContext.Provider>
  );
}
