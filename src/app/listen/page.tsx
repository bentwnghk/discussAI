"use client";

import { useCallback, useEffect, useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { TranscriptDisplay } from "@/components/discuss/transcript-display";
import { LearningNotes } from "@/components/discuss/learning-notes";
import type {
  AdjustLevel,
  ContentLevel,
  DialogueItem,
  LearningNotes as LearningNotesType,
} from "@/types";
import { Headphones, AlertCircle } from "lucide-react";

interface SessionData {
  title: string;
  transcript: DialogueItem[];
  learningNotes: LearningNotesType;
  audioUrl: string | null;
  audioExpiresAt: string;
  audioExpired: boolean;
  adjustedVersions: {
    level: AdjustLevel;
    transcript: DialogueItem[];
    learningNotes: LearningNotesType;
    audioExpired: boolean;
  }[];
}

const LEVEL_LABELS: Record<ContentLevel, string> = {
  simpler: "Simpler 簡單",
  original: "Original 原版",
  advanced: "Advanced 進階",
};

const LEVEL_ORDER: ContentLevel[] = ["simpler", "original", "advanced"];

type SessionResult =
  | { ok: true; data: SessionData; code: string }
  | { ok: false; error: string };

export default function ListenPage() {
  const [code, setCode] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [session, setSession] = useState<SessionData | null>(null);
  const [submittedCode, setSubmittedCode] = useState("");
  const [level, setLevel] = useState<ContentLevel>("original");

  // Pure data loader — performs no state updates, so it can be safely
  // awaited from effects and event handlers alike.
  const loadSession = useCallback(async (rawCode: string): Promise<SessionResult | null> => {
    const upperCode = rawCode.trim().toUpperCase();
    if (!upperCode) return null;

    try {
      const res = await fetch(`/api/public/session?code=${encodeURIComponent(upperCode)}`);
      if (!res.ok) {
        const data = await res.json();
        return { ok: false, error: data.error || "Invalid access code." };
      }
      const data = (await res.json()) as SessionData;
      return { ok: true, data, code: upperCode };
    } catch {
      return { ok: false, error: "Failed to fetch session." };
    }
  }, []);

  const applyResult = useCallback((result: SessionResult | null) => {
    setLoading(false);
    if (!result) return;
    if (!result.ok) {
      setError(result.error);
      return;
    }
    setCode(result.code);
    setSession(result.data);
    setSubmittedCode(result.code);
    setLevel(
      result.data.audioExpired
        ? (result.data.adjustedVersions.find((v) => !v.audioExpired)?.level ?? "original")
        : "original"
    );
  }, []);

  // Pre-fill and auto-load when arriving with ?code=XXXX (e.g. from a QR code).
  useEffect(() => {
    const urlCode = new URLSearchParams(window.location.search).get("code");
    if (!urlCode?.trim()) return;
    let cancelled = false;
    void loadSession(urlCode).then((result) => {
      if (!cancelled) applyResult(result);
    });
    return () => {
      cancelled = true;
    };
  }, [loadSession, applyResult]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const upperCode = code.trim().toUpperCase();
    if (!upperCode) return;

    setCode(upperCode);
    setLoading(true);
    setError(null);
    setSession(null);
    setSubmittedCode("");
    setLevel("original");

    void loadSession(upperCode).then(applyResult);
  };

  const adjusted = session?.adjustedVersions.find((v) => v.level === level);
  const availableLevels = session
    ? LEVEL_ORDER.filter(
        (l) => l === "original" || session.adjustedVersions.some((v) => v.level === l)
      )
    : [];
  const transcript = level === "original" ? session?.transcript : adjusted?.transcript;
  const learningNotes =
    level === "original" ? session?.learningNotes : adjusted?.learningNotes;
  const expired = level === "original" ? session?.audioExpired : adjusted?.audioExpired;

  const audioSrc = `/api/public/audio?code=${encodeURIComponent(submittedCode)}${
    level === "original" ? "" : `&level=${level}`
  }`;

  return (
    <div className="container mx-auto px-4 py-8 max-w-3xl">
      <div className="space-y-6">
        <div className="text-center space-y-2">
          <h1 className="text-3xl font-bold flex items-center justify-center gap-2">
            <Headphones className="size-8" />
            Listen to Discussion
          </h1>
          <p className="text-muted-foreground">
            Enter the access code from your Word document to listen to the discussion audio.
          </p>
        </div>

        <Card>
          <CardContent className="pt-6">
            <form onSubmit={handleSubmit} className="flex gap-3">
              <Input
                value={code}
                onChange={(e) => setCode(e.target.value.toUpperCase())}
                placeholder="e.g. ABC123"
                className="text-center text-lg tracking-widest font-mono"
                maxLength={6}
              />
              <Button type="submit" disabled={loading || !code.trim()}>
                {loading ? "Loading..." : "Listen"}
              </Button>
            </form>
          </CardContent>
        </Card>

        {error && (
          <Card className="border-destructive">
            <CardContent className="pt-6 flex items-center gap-2 text-destructive">
              <AlertCircle className="size-5 shrink-0" />
              <p>{error}</p>
            </CardContent>
          </Card>
        )}

        {session && transcript && (
          <>
            <Card>
              <CardHeader>
                <CardTitle>{session.title}</CardTitle>
              </CardHeader>
              <CardContent className="space-y-4">
                {availableLevels.length > 1 && (
                  <div
                    className={`grid gap-2 ${availableLevels.length === 2 ? "grid-cols-2" : "grid-cols-3"}`}
                    role="group"
                    aria-label="Content level"
                  >
                    {availableLevels.map((l) => (
                      <Button
                        key={l}
                        type="button"
                        size="sm"
                        variant={level === l ? "default" : "outline"}
                        aria-pressed={level === l}
                        onClick={() => setLevel(l)}
                      >
                        {LEVEL_LABELS[l]}
                      </Button>
                    ))}
                  </div>
                )}
                {expired ? (
                  <p className="text-muted-foreground">Audio has expired.</p>
                ) : (
                  <audio
                    key={audioSrc}
                    controls
                    className="w-full"
                    src={audioSrc}
                  >
                    Your browser does not support the audio element.
                  </audio>
                )}
              </CardContent>
            </Card>

            <TranscriptDisplay items={transcript} />
            {learningNotes && <LearningNotes notes={learningNotes} accessCode={submittedCode} />}
          </>
        )}
      </div>
    </div>
  );
}
