"use client";

import { useEffect, useState } from "react";
import { toast } from "sonner";
import { ClipboardList, Download, Loader2, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useCredits } from "@/hooks/use-credits";
import type {
  ContentLevel,
  SessionType,
  WorksheetExercise,
  WorksheetSummaries,
} from "@/types";

const LEVEL_NAMES: Record<ContentLevel, string> = {
  simpler: "Simpler 簡單",
  original: "Original 原版",
  advanced: "Advanced 進階",
};

const EXERCISES: { id: WorksheetExercise; title: string; hint: string }[] = [
  {
    id: "blanks",
    title: "1. Fill in the blanks 填充",
    hint: "Listen and fill in 2-3 key words in every turn, harder towards the end",
  },
  {
    id: "scramble",
    title: "2. Word scramble / translation 重組句子／翻譯",
    hint: "Put the words of idea sentences in order, or translate a Chinese sentence",
  },
  {
    id: "matching",
    title: "3. Matching 配對",
    hint: "Match communication strategies with examples from the discussion",
  },
];

interface WorksheetCardProps {
  sessionId: string;
  sessionType: SessionType;
  /** The version on screen: the worksheet belongs to it. */
  level: ContentLevel;
  worksheets: WorksheetSummaries;
  /** Download file name without the extension. */
  downloadBase: string;
  onGenerated: (info: {
    worksheets: WorksheetSummaries;
    adjustmentsCreditsUsed: number;
  }) => void;
}

export function WorksheetCard({
  sessionId,
  sessionType,
  level,
  worksheets,
  downloadBase,
  onGenerated,
}: WorksheetCardProps) {
  const { refreshBalance } = useCredits();
  const [selected, setSelected] = useState<WorksheetExercise[]>(["blanks", "scramble", "matching"]);
  const [cost, setCost] = useState<number | null>(null);
  const [generating, setGenerating] = useState(false);
  const [downloading, setDownloading] = useState<"student" | "teacher" | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch(`/api/worksheet?sessionType=${sessionType}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { cost?: number } | null) => {
        if (!cancelled && data && typeof data.cost === "number") setCost(data.cost);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sessionType]);

  const existing = worksheets[level];
  const costText =
    cost === null ? null : cost === 0 ? "Free with your own API key" : `${cost} credits`;

  const toggle = (id: WorksheetExercise) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]));

  async function generate() {
    if (generating) return;
    setGenerating(true);
    try {
      const res = await fetch("/api/worksheet", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sessionId, level }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        if (res.status === 402) {
          throw new Error(
            `Insufficient credits. You need ${data.creditsNeeded} credits but have ${data.currentBalance}. Go to Credits page to purchase more.`
          );
        }
        if (data.refunded) toast.info("Your credits have been refunded.");
        throw new Error(data.error || "Failed to generate the worksheet.");
      }
      onGenerated({
        worksheets: data.worksheets,
        adjustmentsCreditsUsed: data.adjustmentsCreditsUsed,
      });
      toast.success("Worksheet ready!");
    } catch (error: unknown) {
      toast.error(error instanceof Error ? error.message : "Failed to generate the worksheet.");
    } finally {
      refreshBalance();
      setGenerating(false);
    }
  }

  async function download(copy: "student" | "teacher") {
    if (selected.length === 0 || downloading) return;
    setDownloading(copy);
    try {
      const res = await fetch("/api/worksheet/docx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sessionId, level, exercises: selected, copy }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.error || "Failed to download the worksheet.");
      }
      const url = URL.createObjectURL(await res.blob());
      const a = document.createElement("a");
      a.href = url;
      a.download = `${downloadBase}-worksheet${level === "original" ? "" : `-${level}`}${
        copy === "teacher" ? "-answers" : ""
      }.docx`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (error: unknown) {
      toast.error(error instanceof Error ? error.message : "Failed to download the worksheet.");
    } finally {
      setDownloading(null);
    }
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <ClipboardList className="size-5" />
          Worksheet 工作紙
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-4">
        <p className="text-sm text-muted-foreground">
          Practise with the {LEVEL_NAMES[level]} version: choose the exercises, then download a
          printable Word worksheet. Each version has its own worksheet.
        </p>

        <fieldset className="space-y-2" disabled={generating}>
          <legend className="sr-only">Exercises</legend>
          {EXERCISES.map((exercise) => (
            <label
              key={exercise.id}
              className="flex cursor-pointer items-start gap-3 rounded-lg border p-3 has-[:checked]:border-primary has-[:checked]:bg-primary/5"
            >
              <input
                type="checkbox"
                className="mt-1 size-4 accent-primary"
                checked={selected.includes(exercise.id)}
                onChange={() => toggle(exercise.id)}
              />
              <span>
                <span className="block text-sm font-semibold">{exercise.title}</span>
                <span className="block text-xs text-muted-foreground">{exercise.hint}</span>
              </span>
            </label>
          ))}
        </fieldset>

        {existing ? (
          <div className="space-y-2">
            <div className="flex flex-wrap gap-2">
              <Button
                onClick={() => download("student")}
                disabled={selected.length === 0 || !!downloading || generating}
              >
                {downloading === "student" ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Download className="mr-2 h-4 w-4" />
                )}
                Student worksheet 學生版
              </Button>
              <Button
                variant="outline"
                onClick={() => download("teacher")}
                disabled={selected.length === 0 || !!downloading || generating}
              >
                {downloading === "teacher" ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <Download className="mr-2 h-4 w-4" />
                )}
                Teacher copy with answers 教師版
              </Button>
              <Button variant="ghost" onClick={generate} disabled={generating || !!downloading}>
                {generating ? (
                  <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                ) : (
                  <RefreshCw className="mr-2 h-4 w-4" />
                )}
                Make a new one{costText ? ` (${costText})` : ""}
              </Button>
            </div>
            {selected.length === 0 && (
              <p className="text-xs text-destructive">Choose at least one exercise.</p>
            )}
            <p className="text-xs text-muted-foreground" suppressHydrationWarning>
              Created {new Date(existing.createdAt).toLocaleString("en-HK", { timeZone: "Asia/Hong_Kong" })}.
              Downloading again is free.
            </p>
          </div>
        ) : (
          <div className="space-y-2">
            <Button onClick={generate} disabled={generating}>
              {generating ? (
                <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              ) : (
                <ClipboardList className="mr-2 h-4 w-4" />
              )}
              {generating ? "Creating worksheet..." : "Create worksheet 建立工作紙"}
            </Button>
            {costText && !generating && (
              <p className="text-xs text-muted-foreground">
                {costText} once for all three exercises; downloads are free afterwards.
              </p>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
