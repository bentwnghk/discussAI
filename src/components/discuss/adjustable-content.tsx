"use client";

import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { Loader2, SlidersHorizontal } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { AudioPlayer } from "@/components/discuss/audio-player";
import { TranscriptDisplay } from "@/components/discuss/transcript-display";
import { LearningNotes } from "@/components/discuss/learning-notes";
import { useCredits } from "@/hooks/use-credits";
import { synthesizeAudio, uploadAudio } from "@/lib/tts-client";
import type {
  AdjustLevel,
  AdjustResponse,
  AdjustedVersions,
  ContentLevel,
  DialogueItem,
  LearningNotes as LearningNotesType,
  SessionType,
} from "@/types";

export interface ActiveContent {
  level: ContentLevel;
  items: DialogueItem[];
  learningNotes: LearningNotesType;
}

interface AdjustableContentProps {
  sessionId: string | null;
  sessionType: SessionType;
  items: DialogueItem[];
  learningNotes: LearningNotesType | null;
  audioSrc: string | null;
  voice?: string | null;
  initialVersions?: AdjustedVersions | null;
  accessCode?: string | null;
  expiryDays?: number | null;
  audioDownloadBase?: string;
  onActiveChange?: (active: ActiveContent) => void;
  onAdjustedVersionSaved?: (info: {
    adjustmentsCreditsUsed: number;
    lastAdjustedAt: string;
  }) => void;
  onPlaybackCharged?: (playbackCreditsUsed: number) => void;
  /** Hide generation UI (intro copy, cost, generation hints) — e.g. admin viewing saved versions. */
  readOnly?: boolean;
  /** Replaces the default transcript + study notes below the audio player. */
  renderSections?: (content: ActiveContent | null) => ReactNode;
  /** Keep the audio player reachable while the page is scrolled past it. */
  floatAudio?: boolean;
}

const LEVEL_LABELS: Record<ContentLevel, { label: string; hint: string }> = {
  simpler: { label: "Simpler 簡單", hint: "Easier words & shorter sentences" },
  original: { label: "Original 原版", hint: "As first generated" },
  advanced: { label: "Advanced 進階", hint: "Richer words & complex sentences" },
};

const LEVEL_ORDER: ContentLevel[] = ["simpler", "original", "advanced"];

export function AdjustableContent({
  sessionId,
  sessionType,
  items,
  learningNotes,
  audioSrc,
  voice = null,
  initialVersions = null,
  accessCode,
  expiryDays,
  audioDownloadBase,
  onActiveChange,
  onAdjustedVersionSaved,
  onPlaybackCharged,
  readOnly = false,
  renderSections,
  floatAudio = false,
}: AdjustableContentProps) {
  const { refreshBalance } = useCredits();
  const [versions, setVersions] = useState<AdjustedVersions>(initialVersions ?? {});
  const [localAudio, setLocalAudio] = useState<Partial<Record<AdjustLevel, string>>>({});
  const [active, setActive] = useState<ContentLevel>("original");
  const [busyLevel, setBusyLevel] = useState<AdjustLevel | null>(null);
  const [progress, setProgress] = useState(0);
  const [progressLabel, setProgressLabel] = useState("");
  const [cost, setCost] = useState<number | null>(null);
  const busyRef = useRef(false);

  useEffect(() => {
    if (readOnly) return;
    let cancelled = false;
    fetch(`/api/adjust?sessionType=${sessionType}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { cost?: number } | null) => {
        if (!cancelled && data && typeof data.cost === "number") setCost(data.cost);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sessionType, readOnly]);

  const content = useMemo<ActiveContent | null>(() => {
    if (active !== "original") {
      const version = versions[active];
      if (version) {
        return {
          level: active,
          items: version.transcript,
          learningNotes: version.learningNotes,
        };
      }
    }
    if (!learningNotes) return null;
    return { level: "original", items, learningNotes };
  }, [active, versions, items, learningNotes]);

  useEffect(() => {
    if (content) onActiveChange?.(content);
  }, [content, onActiveChange]);

  const activeAudio =
    content && content.level !== "original"
      ? localAudio[content.level] ?? versions[content.level]?.audioUrl ?? null
      : audioSrc;

  const audioDownloadName = audioDownloadBase
    ? `${audioDownloadBase}${content && content.level !== "original" ? `-${content.level}` : ""}.mp3`
    : undefined;

  const adjust = useCallback(
    async (level: AdjustLevel) => {
      if (!sessionId || busyRef.current) return;
      busyRef.current = true;
      setBusyLevel(level);
      setProgress(5);
      setProgressLabel("Rewriting transcript and study notes...");

      let generationId: string | null = null;
      try {
        const res = await fetch("/api/adjust", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sessionId, level }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          if (res.status === 402) {
            throw new Error(
              `Insufficient credits. You need ${err.creditsNeeded} credits but have ${err.currentBalance}. Go to Credits page to purchase more.`
            );
          }
          throw new Error(err.error || "Failed to adjust level.");
        }
        const data = (await res.json()) as AdjustResponse;
        generationId = data.generationId;
        if (!data.usedOwnApiKey) refreshBalance();

        setProgress(40);
        setProgressLabel("Generating audio...");
        const blob = await synthesizeAudio(data.items, voice, (done, total) => {
          setProgress(40 + Math.round((done / total) * 50));
          setProgressLabel(`Generating audio ${done}/${total}...`);
        });

        setProgress(92);
        setProgressLabel("Saving...");
        const savedAudioUrl = await uploadAudio(blob, `${level}.mp3`);

        const saveRes = await fetch(`/api/history/${sessionId}/adjusted`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            level,
            transcript: data.items,
            learningNotes: data.learningNotes,
            audioUrl: savedAudioUrl,
            charactersCount: data.charactersCount,
            creditsUsed: data.creditsConsumed,
          }),
        });
        if (!saveRes.ok) throw new Error("Failed to save the adjusted version.");
        const saved = (await saveRes.json()) as {
          adjustedVersions: AdjustedVersions;
          adjustmentsCreditsUsed?: number;
          lastAdjustedAt?: string;
        };

        setLocalAudio((prev) => ({ ...prev, [level]: URL.createObjectURL(blob) }));
        setVersions(saved.adjustedVersions);
        setActive(level);
        if (typeof saved.adjustmentsCreditsUsed === "number" && saved.lastAdjustedAt) {
          onAdjustedVersionSaved?.({
            adjustmentsCreditsUsed: saved.adjustmentsCreditsUsed,
            lastAdjustedAt: saved.lastAdjustedAt,
          });
        }
        setProgress(100);
        toast.success(
          level === "simpler" ? "Simpler version ready!" : "Advanced version ready!"
        );
      } catch (error: unknown) {
        toast.error(error instanceof Error ? error.message : "Failed to adjust level.");
        if (generationId) {
          await fetch("/api/credits/refund", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ generationId }),
          }).catch(() => {});
          toast.info("Your credits have been refunded.");
        }
        refreshBalance();
      } finally {
        busyRef.current = false;
        setBusyLevel(null);
      }
    },
    [sessionId, voice, refreshBalance, onAdjustedVersionSaved]
  );

  const handleSelect = (level: ContentLevel) => {
    if (busyLevel) return;
    if (level === "original" || versions[level as AdjustLevel]) {
      setActive(level);
      return;
    }
    adjust(level as AdjustLevel);
  };

  const costText =
    cost === null ? null : cost === 0 ? "Free with your own API key" : `${cost} credits per new version`;

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <SlidersHorizontal className="size-5" />
            {readOnly ? "Content Level 內容程度" : "Adjust Level 調整程度"}
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          {!readOnly && (
            <p className="text-sm text-muted-foreground">
              Too hard or too easy? Rewrite the audio, transcript and study notes to suit your
              English level. Both versions stay available.
            </p>
          )}
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3" role="group" aria-label="Content level">
            {LEVEL_ORDER.map((level) => {
              const exists = level === "original" || !!versions[level as AdjustLevel];
              const isActive = active === level && exists;
              const isBusy = busyLevel === level;
              return (
                <Button
                  key={level}
                  type="button"
                  variant={isActive ? "default" : "outline"}
                  aria-pressed={isActive}
                  disabled={
                    (!!busyLevel && !isBusy) ||
                    (!exists && !sessionId)
                  }
                  onClick={() => handleSelect(level)}
                  className="h-auto flex-col items-center gap-0.5 py-2"
                >
                  <span className="flex items-center gap-1 font-semibold">
                    {isBusy && <Loader2 className="size-4 animate-spin" />}
                    {LEVEL_LABELS[level].label}
                  </span>
                  <span className="text-xs font-normal opacity-80">
                    {exists
                      ? LEVEL_LABELS[level].hint
                      : readOnly
                        ? "Not generated"
                        : "Tap to generate"}
                  </span>
                </Button>
              );
            })}
          </div>
          {busyLevel && (
            <div className="space-y-2">
              <Progress value={progress} />
              <p className="text-center text-sm text-muted-foreground">{progressLabel}</p>
            </div>
          )}
          {costText && !busyLevel && !readOnly && (
            <p className="text-xs text-muted-foreground">{costText}</p>
          )}
        </CardContent>
      </Card>

      <AudioPlayer
        floatOnScroll={floatAudio}
        src={activeAudio}
        accessCode={accessCode}
        expiryDays={expiryDays}
        downloadFileName={audioDownloadName}
      />

      {renderSections ? (
        renderSections(content)
      ) : (
        <>
          {content && <TranscriptDisplay items={content.items} />}

          {content && (
            <LearningNotes
              notes={content.learningNotes}
              sessionId={readOnly ? null : sessionId}
              onPlaybackCharged={onPlaybackCharged}
            />
          )}
        </>
      )}
    </div>
  );
}
