"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { SessionTabs } from "@/components/history/session-tabs";
import { WorksheetCard } from "@/components/history/worksheet-card";
import { AdjustableContent, type ActiveContent } from "@/components/discuss/adjustable-content";
import { filenamePart, formatCredits } from "@/lib/utils";
import type { SessionDetail as SessionDetailData } from "@/types";
import { FileText, ArrowLeft } from "lucide-react";

/** ISO strings sort chronologically; "" sorts before every date. */
const adjustedAt = (session: SessionDetailData) => session.lastAdjustedAt ?? "";

interface SessionDetailProps {
  /** Fetched on the server so the session is in the first HTML response. */
  initialSession: SessionDetailData | null;
  /**
   * Days until the audio expires (fractional; the audio player rounds up),
   * measured on the server at render time.
   */
  expiryDays: number | null;
  /** The owner's code for teacher copies of kept sessions; null on a kept copy. */
  answersCode?: string | null;
}

export function SessionDetail({ initialSession, expiryDays, answersCode }: SessionDetailProps) {
  const [session, setSession] = useState(initialSession);
  const [activeContent, setActiveContent] = useState<ActiveContent | null>(null);
  // AdjustableContent reads initialVersions only when it mounts, so bumping
  // this key remounts it when a refresh brings versions this page started without.
  const [contentKey, setContentKey] = useState(0);
  const sessionRef = useRef(session);
  useEffect(() => {
    sessionRef.current = session;
  }, [session]);

  const sessionId = session?.id;

  // The server-rendered session paints immediately, but Next.js reuses that
  // copy on back/forward navigation. Re-fetch in the background and adopt the
  // server copy when it knows about a later adjustment than the one on screen.
  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    async function refresh() {
      try {
        const res = await fetch(`/api/history/${sessionId}`);
        if (!res.ok || cancelled) return;
        const incoming = (await res.json()) as SessionDetailData;
        if (cancelled) return;
        const current = sessionRef.current;
        // Never replace what is on screen with an older copy.
        if (!current || adjustedAt(incoming) < adjustedAt(current)) return;
        const versionsChanged = adjustedAt(incoming) > adjustedAt(current);
        if (
          !versionsChanged &&
          incoming.title === current.title &&
          incoming.totalCreditsUsed === current.totalCreditsUsed
        ) {
          return;
        }
        if (versionsChanged) setContentKey((key) => key + 1);
        setSession(incoming);
      } catch {
        // keep the server-rendered copy
      }
    }
    refresh();
    return () => {
      cancelled = true;
    };
  }, [sessionId]);

  // Download file names, built from the session title so they are readable.
  // Never rendered.
  const titlePart = session ? filenamePart(session.title) : "";
  const baseName = titlePart ? `Mr.NG-DiscussAI-${titlePart}` : "Mr.NG-DiscussAI";
  const audioDownloadBase = session ? `${baseName}-audio` : undefined;
  const worksheetDownloadBase = baseName;
  const docxDownloadName = session ? `${baseName}-notes.docx` : undefined;

  const handleExportDocx = useCallback(async () => {
    if (!session) return;
    const exportItems = activeContent?.items ?? session.transcript;
    const exportNotes = activeContent?.learningNotes ?? session.learningNotes;
    try {
      const res = await fetch("/api/export/docx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          transcript: exportItems,
          learningNotes: exportNotes,
          title: session.title,
          extractedText: session.inputText,
          accessCode: session.accessCode,
          sessionType: session.sessionType,
        }),
      });
      if (!res.ok) throw new Error("Export failed.");
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      const base = (docxDownloadName || "Mr.NG-DiscussAI-notes.docx").replace(/\.docx$/, "");
      const levelSuffix = activeContent && activeContent.level !== "original" ? `-${activeContent.level}` : "";
      a.download = `${base}${levelSuffix}.docx`;
      a.click();
      URL.revokeObjectURL(url);
    } catch {
      // silently fail
    }
  }, [session, activeContent, docxDownloadName]);

  const handlePlaybackCharged = useCallback((playbackCreditsUsed: number) => {
    setSession((prev) =>
      prev
        ? {
            ...prev,
            playbackCreditsUsed,
            totalCreditsUsed:
              Math.round(
                (prev.generationCost +
                  prev.adjustmentsCreditsUsed +
                  playbackCreditsUsed +
                  prev.practiceCreditsUsed) *
                  10
              ) / 10,
          }
        : prev
    );
  }, []);

  const handleWorksheetGenerated = useCallback(
    ({
      worksheets,
      adjustmentsCreditsUsed,
    }: {
      worksheets: SessionDetailData["worksheets"];
      adjustmentsCreditsUsed: number;
    }) =>
      setSession((prev) =>
        prev
          ? {
              ...prev,
              worksheets,
              adjustmentsCreditsUsed,
              totalCreditsUsed:
                Math.round(
                  (prev.generationCost +
                    adjustmentsCreditsUsed +
                    prev.playbackCreditsUsed +
                    prev.practiceCreditsUsed) *
                    10
                ) / 10,
            }
          : prev
      ),
    []
  );

  if (!session) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-5xl">
        <Card>
          <CardContent className="py-12 text-center">
            <p className="text-muted-foreground">Session not found.</p>
            <Link href="/history">
              <Button className="mt-4">
                <ArrowLeft className="mr-2 h-4 w-4" />
                Back to History
              </Button>
            </Link>
          </CardContent>
        </Card>
      </div>
    );
  }

  return (
    <div className="container mx-auto px-4 py-8 max-w-5xl">
      <div className="space-y-6">
        <div className="space-y-3">
          <div>
            <h1 className="text-2xl font-bold">{session.title}</h1>
            {/* Also rendered on the server; suppress in case its ICU formats
                en-HK dates differently from the browser */}
            <p className="text-sm text-muted-foreground" suppressHydrationWarning>
              {new Date(session.lastAdjustedAt ?? session.createdAt).toLocaleString("en-HK", {
                timeZone: "Asia/Hong_Kong",
              })}
              {" | "}
              {session.usedOwnApiKey
                ? `HK$${session.ttsCostHKD.toFixed(2)}`
                : `${formatCredits(session.totalCreditsUsed)} credits`}
            </p>
          </div>
          {/* Below the subtitle so title and subtitle get the full row width. */}
          <div className="flex flex-wrap gap-2">
            {/* A kept copy is not exported: the notes' QR link would share the teacher's code. */}
            <Button
              variant="outline"
              onClick={handleExportDocx}
              disabled={session.sourceSessionId != null}
              title={
                session.sourceSessionId
                  ? "Not available on a kept copy"
                  : undefined
              }
            >
              <FileText className="mr-2 h-4 w-4" />
              Export to Word
            </Button>
            <Link href="/history">
              <Button variant="outline">
                <ArrowLeft className="mr-2 h-4 w-4" />
                Back
              </Button>
            </Link>
          </div>
        </div>

        <Separator />

        <AdjustableContent
          key={contentKey}
          sessionId={session.id}
          sessionType={session.sessionType}
          items={session.transcript}
          learningNotes={session.learningNotes}
          audioSrc={session.audioUrl}
          voice={session.sessionType === "response" ? session.ttsVoice : null}
          initialVersions={session.adjustedVersions}
          accessCode={session.accessCode}
          expiryDays={expiryDays}
          audioDownloadBase={audioDownloadBase}
          onActiveChange={setActiveContent}
          floatAudio
          renderSections={(content) => (
            <SessionTabs
              taskText={session.inputText}
              content={content}
              sessionId={session.id}
              onPlaybackCharged={handlePlaybackCharged}
              worksheet={
                content && (
                  <WorksheetCard
                    sessionId={session.id}
                    sessionType={session.sessionType}
                    level={content.level}
                    worksheets={session.worksheets}
                    answersCode={answersCode}
                    needsAnswersCode={session.sourceSessionId != null}
                    noAudio={session.levelsWithoutAudio.includes(content.level)}
                    downloadBase={worksheetDownloadBase}
                    onGenerated={handleWorksheetGenerated}
                  />
                )
              }
            />
          )}
          onPlaybackCharged={handlePlaybackCharged}
          onAdjustedVersionSaved={({ adjustmentsCreditsUsed, lastAdjustedAt }) =>
            setSession((prev) =>
              prev
                ? {
                    ...prev,
                    adjustmentsCreditsUsed,
                    totalCreditsUsed:
                      Math.round(
                        (prev.generationCost +
                          adjustmentsCreditsUsed +
                          prev.playbackCreditsUsed +
                          prev.practiceCreditsUsed) *
                          10
                      ) / 10,
                    lastAdjustedAt,
                  }
                : prev
            )
          }
        />
      </div>
    </div>
  );
}
