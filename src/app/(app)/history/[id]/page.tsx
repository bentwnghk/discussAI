"use client";

import { useEffect, useState, useCallback } from "react";
import { useParams } from "next/navigation";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { AdjustableContent, type ActiveContent } from "@/components/discuss/adjustable-content";
import type {
  AdjustedVersions,
  DialogueItem,
  LearningNotes as LearningNotesType,
  SessionType,
} from "@/types";
import { FileText, ArrowLeft } from "lucide-react";

interface SessionData {
  id: string;
  title: string;
  sessionType: SessionType;
  dialogueMode: string;
  inputMethod: string;
  inputText: string | null;
  transcript: DialogueItem[];
  learningNotes: LearningNotesType;
  audioUrl: string | null;
  ttsVoice: string | null;
  adjustedVersions: AdjustedVersions | null;
  audioExpiresAt: string | null;
  accessCode: string | null;
  charactersCount: number;
  ttsCostHKD: number;
  usedOwnApiKey: boolean;
  generationCost: number;
  adjustmentsCreditsUsed: number;
  totalCreditsUsed: number;
  lastAdjustedAt: string | null;
  createdAt: string;
}

export default function SessionDetailPage() {
  const params = useParams();
  const [session, setSession] = useState<SessionData | null>(null);
  const [loading, setLoading] = useState(true);
  const [audioSrc, setAudioSrc] = useState<string | null>(null);
  const [audioDownloadBase, setAudioDownloadBase] = useState<string | undefined>();
  const [expiryDays, setExpiryDays] = useState<number | null>(null);
  const [activeContent, setActiveContent] = useState<ActiveContent | null>(null);
  const [docxDownloadName, setDocxDownloadName] = useState<string | undefined>();

  useEffect(() => {
    async function load() {
      try {
        const res = await fetch(`/api/history/${params.id}`);
        if (!res.ok) throw new Error("Not found");
        const data = await res.json();
        setSession(data);

        if (data.audioUrl) {
          setAudioSrc(data.audioUrl);
        }

        const timestamp = new Date(data.createdAt).toLocaleString("en-HK", { timeZone: "Asia/Hong_Kong" }).replace(/[/:, ]/g, "-");
        setAudioDownloadBase(`Mr.NG-DiscussAI-audio-${timestamp}`);
        setDocxDownloadName(`Mr.NG-DiscussAI-notes-${timestamp}.docx`);

        if (data.audioExpiresAt) {
          setExpiryDays((new Date(data.audioExpiresAt).getTime() - Date.now()) / (24 * 60 * 60 * 1000));
        }
      } catch {
        // session not found
      } finally {
        setLoading(false);
      }
    }
    load();
  }, [params.id]);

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

  if (loading) {
    return (
      <div className="container mx-auto px-4 py-8 max-w-5xl">
        <p className="text-center text-muted-foreground">Loading...</p>
      </div>
    );
  }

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
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-2xl font-bold">{session.title}</h1>
            <p className="text-sm text-muted-foreground">
              {new Date(session.lastAdjustedAt ?? session.createdAt).toLocaleString("en-HK", {
                timeZone: "Asia/Hong_Kong",
              })}
              {" | "}
              {session.usedOwnApiKey
                ? `HK$${session.ttsCostHKD.toFixed(2)}`
                : `${session.totalCreditsUsed} credits`}
            </p>
          </div>
          <div className="flex gap-2">
            <Button variant="outline" onClick={handleExportDocx}>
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

        {session.inputText && (
          <Card>
            <CardHeader>
              <CardTitle>📌 Task 任務</CardTitle>
            </CardHeader>
            <CardContent>
              <div className="max-h-64 overflow-y-auto rounded-md bg-muted p-4">
                <pre className="whitespace-pre-wrap text-sm leading-relaxed font-sans">
                  {session.inputText}
                </pre>
              </div>
            </CardContent>
          </Card>
        )}

        <AdjustableContent
          sessionId={session.id}
          sessionType={session.sessionType}
          items={session.transcript}
          learningNotes={session.learningNotes}
          audioSrc={audioSrc}
          voice={session.sessionType === "response" ? session.ttsVoice : null}
          initialVersions={session.adjustedVersions}
          accessCode={session.accessCode}
          expiryDays={expiryDays}
          audioDownloadBase={audioDownloadBase}
          onActiveChange={setActiveContent}
          onAdjustedVersionSaved={({ adjustmentsCreditsUsed, lastAdjustedAt }) =>
            setSession((prev) =>
              prev
                ? {
                    ...prev,
                    adjustmentsCreditsUsed,
                    totalCreditsUsed: prev.generationCost + adjustmentsCreditsUsed,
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
