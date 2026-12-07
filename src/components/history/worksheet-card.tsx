"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { toast } from "sonner";
import { ArrowRight, ClipboardList, Download, Gamepad2, Loader2, Lock, RefreshCw } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Stars } from "@/components/practice/practice-ui";
import { useCredits } from "@/hooks/use-credits";
import { cn, formatCredits } from "@/lib/utils";
import { EXERCISE_LABELS } from "@/lib/worksheet/practice";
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
  /** This version's audio file is gone: Fill in the blanks cannot be played or printed. */
  noAudio?: boolean;
  /** Shown to the owner: students who kept this session need this code for the teacher copy. */
  answersCode?: string | null;
  /** This session is a kept copy: the teacher copy needs the answers code from its owner. */
  needsAnswersCode?: boolean;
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
  noAudio = false,
  answersCode = null,
  needsAnswersCode = false,
  downloadBase,
  onGenerated,
}: WorksheetCardProps) {
  const { refreshBalance } = useCredits();
  const [selected, setSelected] = useState<WorksheetExercise[]>(["blanks", "scramble", "matching"]);
  const [cost, setCost] = useState<number | null>(null);
  const [practiceCost, setPracticeCost] = useState<number | null>(null);
  const [generating, setGenerating] = useState(false);
  const [mode, setMode] = useState<"word" | "online">("online");
  const [downloading, setDownloading] = useState<"student" | "teacher" | null>(null);
  const [answersCodeInput, setAnswersCodeInput] = useState("");
  const [answersCodeError, setAnswersCodeError] = useState<string | null>(null);

  // The code the teacher gave is remembered per session, so it is typed once per browser session.
  useEffect(() => {
    if (!needsAnswersCode) return;
    const loadRemembered = async () => {
      setAnswersCodeInput(
        window.sessionStorage.getItem(`mrng-answers-code:${sessionId}`) ?? ""
      );
    };
    void loadRemembered();
  }, [needsAnswersCode, sessionId]);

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

  useEffect(() => {
    let cancelled = false;
    fetch("/api/worksheet/coach")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: { cost?: number } | null) => {
        if (!cancelled && data && typeof data.cost === "number") setPracticeCost(data.cost);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  const existing = worksheets[level];
  const practiceCostText =
    practiceCost === null || practiceCost === 0
      ? null
      : `${formatCredits(practiceCost)} credits each`;
  const costText =
    cost === null ? null : cost === 0 ? "Free with your own API key" : `${cost} credits`;

  const chosen = selected.filter((id) => !(id === "blanks" && noAudio));
  // The teacher copy stays locked until the answers code is in.
  const teacherLocked = needsAnswersCode && !answersCodeInput.trim();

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
    if (chosen.length === 0 || downloading) return;
    if (copy === "teacher" && needsAnswersCode && !answersCodeInput.trim()) return;
    setDownloading(copy);
    if (copy === "teacher") setAnswersCodeError(null);
    try {
      const res = await fetch("/api/worksheet/docx", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          sessionId,
          level,
          exercises: chosen,
          copy,
          ...(needsAnswersCode ? { answersCode: answersCodeInput.trim() } : {}),
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        if (copy === "teacher" && res.status === 403) {
          setAnswersCodeError(err.error || "That answers code is not right.");
          return;
        }
        throw new Error(err.error || "Failed to download the worksheet.");
      }
      if (needsAnswersCode) {
        window.sessionStorage.setItem(`mrng-answers-code:${sessionId}`, answersCodeInput.trim());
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
          Practise with the {LEVEL_NAMES[level]} version. Each version has its own worksheet.
        </p>

        {existing ? (
          <div className="space-y-4">
            <div role="radiogroup" aria-label="How to practise" className="grid gap-3 sm:grid-cols-2">
              {(
                [
                  {
                    id: "online",
                    icon: Gamepad2,
                    title: "Play online 線上練習",
                    text: "Interactive games with audio, hints and instant feedback",
                  },
                  {
                    id: "word",
                    icon: Download,
                    title: "Print it 下載 Word",
                    text: "A printable Word worksheet, with a teacher copy",
                  },
                ] as const
              ).map((option) => (
                <button
                  key={option.id}
                  type="button"
                  role="radio"
                  aria-checked={mode === option.id}
                  onClick={() => setMode(option.id)}
                  className={cn(
                    "flex items-start gap-3 rounded-xl border-2 p-3 text-left transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
                    mode === option.id ? "border-primary bg-primary/5" : "hover:bg-muted"
                  )}
                >
                  <option.icon className="mt-0.5 size-5 shrink-0" />
                  <span>
                    <span className="block text-sm font-semibold">{option.title}</span>
                    <span className="block text-xs text-muted-foreground">{option.text}</span>
                  </span>
                </button>
              ))}
            </div>

            {mode === "online" ? (
              <div className="space-y-3">
                <div className="flex flex-wrap items-center gap-3">
                  <Link href={`/history/${sessionId}/practice?level=${level}`}>
                    <Button className="h-10 gap-2 px-4">
                      <Gamepad2 className="size-4" />
                      Start practising 開始練習
                    </Button>
                  </Link>
                  <Button variant="ghost" onClick={generate} disabled={generating}>
                    {generating ? (
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                      <RefreshCw className="mr-2 h-4 w-4" />
                    )}
                    Make a new one{costText ? ` (${costText})` : ""}
                  </Button>
                </div>
                <p className="text-xs text-muted-foreground">
                  Opens a new page with the audio and the three games, without the transcript or study
                  notes. Your best scores are saved.
                  {noAudio ? " Listen & Fill is off: the audio of this version is no longer stored." : ""}
                  {practiceCostText ? ` The AI tutor's hints and feedback cost ${practiceCostText}.` : ""}
                </p>
                {existing.scores && Object.keys(existing.scores).length > 0 && (
                  <ul className="flex flex-wrap gap-2 text-xs">
                    {EXERCISES.map((exercise) => {
                      const score = existing.scores?.[exercise.id];
                      return score ? (
                        <li
                          key={exercise.id}
                          className="flex items-center gap-1.5 rounded-full bg-muted px-3 py-1 font-medium"
                        >
                          {EXERCISE_LABELS[exercise.id]}
                          <Stars count={score.stars} size="size-3.5" />
                          {score.percent}%
                        </li>
                      ) : null;
                    })}
                  </ul>
                )}
              </div>
            ) : (
              <div className="space-y-3">
                <fieldset className="space-y-2" disabled={generating}>
                  <legend className="sr-only">Exercises</legend>
                  {EXERCISES.map((exercise) => (
                    <label
                      key={exercise.id}
                      className="flex cursor-pointer items-start gap-3 rounded-lg border p-3 has-[:checked]:border-primary has-[:checked]:bg-primary/5 has-[:disabled]:cursor-not-allowed has-[:disabled]:opacity-60"
                    >
                      <input
                        type="checkbox"
                        className="mt-1 size-4 accent-primary"
                        checked={chosen.includes(exercise.id)}
                        disabled={exercise.id === "blanks" && noAudio}
                        onChange={() => toggle(exercise.id)}
                      />
                      <span>
                        <span className="block text-sm font-semibold">{exercise.title}</span>
                        <span className="block text-xs text-muted-foreground">
                          {exercise.id === "blanks" && noAudio
                            ? "Not available: the audio of this version is no longer stored"
                            : exercise.hint}
                        </span>
                      </span>
                    </label>
                  ))}
                </fieldset>
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    onClick={() => download("student")}
                    disabled={chosen.length === 0 || !!downloading || generating}
                  >
                    {downloading === "student" ? (
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : (
                      <Download className="mr-2 h-4 w-4" />
                    )}
                    Student worksheet 學生版
                  </Button>
                  {/* Kept as one unit, so the code and the button it unlocks never wrap apart. */}
                  {needsAnswersCode && (
                    <div className="flex items-center gap-2">
                      <Input
                        value={answersCodeInput}
                        onChange={(e) => {
                          setAnswersCodeInput(e.target.value.toUpperCase());
                          setAnswersCodeError(null);
                        }}
                        placeholder="Answers code"
                        aria-label="Answers code from your teacher"
                        className="w-40 font-mono tracking-widest uppercase"
                        maxLength={6}
                      />
                      <ArrowRight
                        className="size-4 shrink-0 text-muted-foreground"
                        aria-hidden="true"
                      />
                    </div>
                  )}
                  <Button
                    variant="outline"
                    onClick={() => download("teacher")}
                    disabled={chosen.length === 0 || !!downloading || generating || teacherLocked}
                  >
                    {downloading === "teacher" ? (
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                    ) : teacherLocked ? (
                      <Lock className="mr-2 h-4 w-4" />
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
                {needsAnswersCode && answersCodeError && (
                  <p className="text-xs text-destructive">{answersCodeError}</p>
                )}
                {chosen.length === 0 && (
                  <p className="text-xs text-destructive">Choose at least one exercise.</p>
                )}
                {answersCode && (
                  <p className="text-xs text-muted-foreground">
                    A student who kept this session can download the teacher copy only with this
                    code:{" "}
                    <span className="font-mono font-semibold text-foreground">{answersCode}</span>
                  </p>
                )}
                <p className="text-xs text-muted-foreground" suppressHydrationWarning>
                  Created {new Date(existing.createdAt).toLocaleString("en-HK", { timeZone: "Asia/Hong_Kong" })}.
                  Downloading again is free.
                </p>
              </div>
            )}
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
                {costText} once for all three exercises. Then print it as a Word file for free, or play
                it online.
              </p>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  );
}
