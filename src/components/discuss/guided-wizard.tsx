"use client";

import { useRef, useState } from "react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import { ImageRegionSelector } from "@/components/discuss/image-region-selector";
import { cropImage, prepareImageForOcr, type CropRect } from "@/lib/image-client";
import type { StudentIdea, WizardKind, WizardPromptsResponse } from "@/types";
import {
  ArrowLeft,
  ArrowRight,
  Camera,
  Check,
  ImagePlus,
  Loader2,
  Undo2,
  Lightbulb,
  Pencil,
  Sparkles,
  X,
} from "lucide-react";

export type ThinkingMode = "quick" | "guided";

const MIN_IDEA_LENGTH = 4;

interface ModeToggleProps {
  value: ThinkingMode;
  onChange: (mode: ThinkingMode) => void;
  disabled?: boolean;
}

export function ModeToggle({ value, onChange, disabled }: ModeToggleProps) {
  const options: { value: ThinkingMode; title: string; desc: string; icon: string }[] = [
    {
      value: "guided",
      title: "Guided mode",
      desc: "Share your own ideas first, then AI helps you grow them",
      icon: "🌱",
    },
    { value: "quick", title: "Quick mode", desc: "AI writes it all for you right away", icon: "⚡" },
  ];
  return (
    <div role="radiogroup" aria-label="Mode" className="grid gap-3 sm:grid-cols-2">
      {options.map((opt) => {
        const active = value === opt.value;
        return (
          <button
            key={opt.value}
            type="button"
            role="radio"
            aria-checked={active}
            disabled={disabled}
            onClick={() => onChange(opt.value)}
            className={cn(
              "rounded-xl border p-3 text-left transition-colors disabled:opacity-50",
              active
                ? "border-primary bg-primary/5 ring-2 ring-primary/30"
                : "hover:bg-muted/60"
            )}
          >
            <div className="font-medium">
              <span className="mr-1.5">{opt.icon}</span>
              {opt.title}
            </div>
            <div className="text-xs text-muted-foreground mt-0.5">{opt.desc}</div>
          </button>
        );
      })}
    </div>
  );
}

const ENCOURAGEMENTS = [
  "Every idea counts. There is no wrong answer here! 🌟",
  "Short notes are fine. Write in English, Chinese, or both. 💬",
  "Take your time. Thinking is the most important part. 🧠",
  "Not sure? Try one of the guiding questions below. 💡",
];

interface GuidedWizardProps {
  kind: WizardKind;
  data: WizardPromptsResponse;
  isGenerating: boolean;
  onCancel: () => void;
  onComplete: (ideas: StudentIdea[]) => void;
}

export function GuidedWizard({
  kind,
  data,
  isGenerating,
  onCancel,
  onComplete,
}: GuidedWizardProps) {
  const total = data.prompts.length;
  const isResponse = kind === "response";
  const [step, setStep] = useState(0);
  const [answers, setAnswers] = useState<string[]>(() => data.prompts.map(() => ""));
  const [showHints, setShowHints] = useState<Record<number, boolean>>({});
  const [scanning, setScanning] = useState<Record<number, boolean>>({});
  const [scanNotice, setScanNotice] = useState<Record<number, { kind: "ok" | "empty" | "error"; message: string; undoTo?: string }>>({});
  const answersRef = useRef(answers);
  answersRef.current = answers;
  const [pending, setPending] = useState<{ index: number; file: File; url: string } | null>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);
  const uploadInputRef = useRef<HTMLInputElement>(null);

  const isReview = step === total;
  const current = data.prompts[step];
  const currentAnswer = answers[step] ?? "";
  const isScanning = !!scanning[step];
  const canContinue = currentAnswer.trim().length >= MIN_IDEA_LENGTH && !isScanning;
  const allFilled = answers.every((a) => a.trim().length >= MIN_IDEA_LENGTH);

  const setAnswer = (index: number, value: string) =>
    setAnswers((prev) => prev.map((a, i) => (i === index ? value : a)));

  const handlePhoto = async (index: number, file: File) => {
    setScanning((p) => ({ ...p, [index]: true }));
    setScanNotice((p) => {
      const { [index]: _removed, ...rest } = p;
      void _removed;
      return rest;
    });
    try {
      const prepared = await prepareImageForOcr(file);
      const formData = new FormData();
      formData.append("image", prepared);
      formData.append("context", data.prompts[index].prompt);
      const res = await fetch("/api/wizard/ocr", { method: "POST", body: formData });
      const json = await res.json().catch(() => null);
      if (!res.ok || !json) {
        throw new Error(json?.error || "Sorry, we couldn't read that photo. Please try again.");
      }
      const text = String(json.text ?? "").trim();
      if (!text) {
        setScanNotice((p) => ({
          ...p,
          [index]: {
            kind: "empty",
            message:
              "We couldn't find any writing in that photo. Try again in bright light, with the page flat and filling the picture.",
          },
        }));
        return;
      }
      const before = answersRef.current[index];
      setAnswers((prev) =>
        prev.map((a, i) =>
          i === index ? (a.trim() ? `${a.trimEnd()}\n${text}` : text) : a
        )
      );
      setScanNotice((p) => ({
        ...p,
        [index]: {
          kind: "ok",
          message:
            "We typed up your notes and fixed spelling. Please read them and fix anything that looks wrong.",
          undoTo: before,
        },
      }));
    } catch (error: unknown) {
      const message =
        error instanceof Error ? error.message : "Sorry, we couldn't read that photo.";
      setScanNotice((p) => ({ ...p, [index]: { kind: "error", message } }));
      toast.error(message);
    } finally {
      setScanning((p) => ({ ...p, [index]: false }));
    }
  };

  const clearPending = () => {
    setPending((p) => {
      if (p) URL.revokeObjectURL(p.url);
      return null;
    });
  };

  const onFileChosen = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    clearPending();
    setPending({ index: step, file, url: URL.createObjectURL(file) });
  };

  const onRegionConfirmed = async (rect: CropRect | null) => {
    if (!pending) return;
    const { index, file } = pending;
    clearPending();
    if (!rect) {
      void handlePhoto(index, file);
      return;
    }
    try {
      void handlePhoto(index, await cropImage(file, rect));
    } catch (error: unknown) {
      const message =
        error instanceof Error ? error.message : "Sorry, we couldn't crop that photo.";
      setScanNotice((p) => ({ ...p, [index]: { kind: "error", message } }));
      toast.error(message);
    }
  };

  const handleSubmit = () => {
    onComplete(
      data.prompts.map((p, i) => ({ prompt: p.prompt, idea: answers[i].trim() }))
    );
  };

  return (
    <div className="space-y-5">
      <div className="flex items-start justify-between gap-3">
        <div className="space-y-1">
          <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
            {isResponse ? "Your question" : "Today's topic"}
          </p>
          <p className="font-medium leading-snug">{data.topic}</p>
        </div>
        <Button
          variant="ghost"
          size="sm"
          onClick={onCancel}
          disabled={isGenerating}
          aria-label="Leave guided mode"
        >
          <X className="mr-1 h-4 w-4" /> Exit
        </Button>
      </div>

      <div className="space-y-1.5">
        <Progress value={((isReview ? total : step) / total) * 100} />
        <p className="text-xs text-muted-foreground">
          {isReview
            ? "Final check"
            : isResponse
              ? "Your ideas"
              : `Question ${step + 1} of ${total}`}
        </p>
      </div>

      {!isReview && current && (
        <div key={step} className="space-y-4 animate-in fade-in slide-in-from-right-2 duration-300">
          {step === 0 && data.context && (
            <div className="rounded-lg bg-muted p-3 text-sm text-muted-foreground">
              <span className="font-medium text-foreground">Background: </span>
              {data.context}
            </div>
          )}

          <div className="rounded-xl border-l-4 border-primary bg-primary/5 p-4">
            <p className="text-sm text-muted-foreground mb-1">
              {step === 0
                ? "Let's start with your own thinking. 👋"
                : "Great job so far! Let's keep going."}
            </p>
            <p className="text-lg font-semibold leading-snug">{current.prompt}</p>
          </div>

          <div className="space-y-2">
            <label htmlFor={`idea-${step}`} className="text-sm font-medium">
              {isResponse
                ? "What would you say in answer to this question? Why do you think so?"
                : "What do you think about this? What ideas come to your mind?"}
            </label>
            <Textarea
              id={`idea-${step}`}
              value={currentAnswer}
              onChange={(e) => setAnswer(step, e.target.value)}
              rows={5}
              maxLength={4000}
              placeholder="Write your ideas here, in any words you like. English, Chinese, or both. It's okay if it's not perfect!"
              autoFocus
              disabled={isScanning}
            />

            <div className="rounded-lg border border-dashed p-3 space-y-2">
              <p className="text-sm font-medium">✍️ Already wrote your ideas on paper?</p>
              <p className="text-xs text-muted-foreground">
                Take a photo of your handwritten notes and we&apos;ll type them up for you. You can
                still edit them afterwards.
              </p>
              <input
                ref={cameraInputRef}
                type="file"
                accept="image/*"
                capture="environment"
                className="hidden"
                onChange={onFileChosen}
              />
              <input
                ref={uploadInputRef}
                type="file"
                accept="image/jpeg,image/png,image/webp,image/heic,image/heif"
                className="hidden"
                onChange={onFileChosen}
              />
              {pending && pending.index === step && !isScanning && (
                <ImageRegionSelector
                  src={pending.url}
                  onConfirm={(rect) => void onRegionConfirmed(rect)}
                  onCancel={clearPending}
                />
              )}
              <div className="flex flex-wrap gap-2">
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={isScanning}
                  onClick={() => cameraInputRef.current?.click()}
                >
                  <Camera className="mr-1.5 h-4 w-4" /> Take a photo
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={isScanning}
                  onClick={() => uploadInputRef.current?.click()}
                >
                  <ImagePlus className="mr-1.5 h-4 w-4" /> Upload a photo
                </Button>
              </div>

              {isScanning && (
                <p role="status" className="flex items-center gap-2 text-sm text-muted-foreground">
                  <Loader2 className="h-4 w-4 animate-spin" /> Reading your handwriting... this
                  takes a few seconds.
                </p>
              )}
              {!isScanning && scanNotice[step] && (
                <div
                  role={scanNotice[step].kind === "ok" ? "status" : "alert"}
                  className={cn(
                    "rounded-md p-2 text-sm",
                    scanNotice[step].kind === "ok"
                      ? "bg-green-50 text-green-900 dark:bg-green-950/40 dark:text-green-200"
                      : "bg-amber-50 text-amber-900 dark:bg-amber-950/40 dark:text-amber-200"
                  )}
                >
                  <p>{scanNotice[step].message}</p>
                  {scanNotice[step].kind === "ok" && scanNotice[step].undoTo !== undefined && (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="mt-1 h-7 px-2"
                      onClick={() => {
                        setAnswer(step, scanNotice[step].undoTo ?? "");
                        setScanNotice((p) => {
                          const { [step]: _removed, ...rest } = p;
                          void _removed;
                          return rest;
                        });
                      }}
                    >
                      <Undo2 className="mr-1 h-3.5 w-3.5" /> Undo
                    </Button>
                  )}
                </div>
              )}
            </div>
            <p className="text-xs text-muted-foreground">
              {ENCOURAGEMENTS[step % ENCOURAGEMENTS.length]}
            </p>
          </div>

          <div>
            {showHints[step] ? (
              <div className="rounded-lg border border-amber-300/60 bg-amber-50 p-3 dark:border-amber-500/30 dark:bg-amber-950/40">
                <p className="mb-1.5 flex items-center gap-1.5 text-sm font-medium text-amber-900 dark:text-amber-200">
                  <Lightbulb className="h-4 w-4" /> Questions to help you think
                </p>
                <ul className="list-disc space-y-1 pl-5 text-sm text-amber-900/90 dark:text-amber-100/90">
                  {current.hints.map((h, i) => (
                    <li key={i}>{h}</li>
                  ))}
                </ul>
              </div>
            ) : (
              <Button
                variant="outline"
                size="sm"
                onClick={() => setShowHints((p) => ({ ...p, [step]: true }))}
              >
                <Lightbulb className="mr-1.5 h-4 w-4" />
                I&apos;m not sure. Give me something to think about
              </Button>
            )}
          </div>

          <div className="flex items-center justify-between pt-1">
            <Button
              variant="ghost"
              onClick={() => setStep((s) => s - 1)}
              disabled={step === 0}
            >
              <ArrowLeft className="mr-1.5 h-4 w-4" /> Back
            </Button>
            <Button onClick={() => setStep((s) => s + 1)} disabled={!canContinue}>
              {step === total - 1 ? "Review my ideas" : "Next question"}
              <ArrowRight className="ml-1.5 h-4 w-4" />
            </Button>
          </div>
          {!canContinue && currentAnswer.length > 0 && (
            <p className="text-xs text-muted-foreground text-right">
              Add a little more. Even a few words will do!
            </p>
          )}
        </div>
      )}

      {isReview && (
        <div className="space-y-4 animate-in fade-in slide-in-from-right-2 duration-300">
          <div>
            <p className="text-lg font-semibold">
              Wonderful! Here are your ideas. 🎉
            </p>
            <p className="text-sm text-muted-foreground">
              Read them once more. Is there anything you&apos;d like to add or change? Next, AI will
              help you {isResponse ? "develop" : "discuss and develop"} these ideas and show you
              the English words and sentence patterns to express them well.
            </p>
          </div>

          <div className="space-y-3">
            {data.prompts.map((p, i) => (
              <div key={i} className="rounded-lg border p-3">
                <div className="flex items-start justify-between gap-2">
                  <p className="text-sm font-medium leading-snug">{p.prompt}</p>
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={() => setStep(i)}
                    disabled={isGenerating}
                    aria-label={`Edit idea ${i + 1}`}
                  >
                    <Pencil className="h-3.5 w-3.5" />
                  </Button>
                </div>
                <p className="mt-1.5 whitespace-pre-wrap rounded-md bg-muted p-2 text-sm">
                  {answers[i].trim() || (
                    <span className="text-muted-foreground">Nothing yet. Tap edit to add an idea.</span>
                  )}
                </p>
              </div>
            ))}
          </div>

          <div className="flex items-center justify-between pt-1">
            <Button
              variant="ghost"
              onClick={() => setStep(total - 1)}
              disabled={isGenerating}
            >
              <ArrowLeft className="mr-1.5 h-4 w-4" /> Back
            </Button>
            <Button onClick={handleSubmit} disabled={!allFilled || isGenerating} size="lg">
              {isGenerating ? (
                "Working on it..."
              ) : (
                <>
                  <Sparkles className="mr-2 h-4 w-4" />
                  {isResponse ? "Help me develop my response" : "Help me develop my discussion"}
                </>
              )}
            </Button>
          </div>
          <p className="text-xs text-muted-foreground flex items-center gap-1">
            <Check className="h-3 w-3" /> Your ideas stay at the heart of what AI creates.
          </p>
        </div>
      )}
    </div>
  );
}
