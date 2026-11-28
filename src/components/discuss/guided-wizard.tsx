"use client";

import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Progress } from "@/components/ui/progress";
import { cn } from "@/lib/utils";
import type { StudentIdea, WizardKind, WizardPromptsResponse } from "@/types";
import {
  ArrowLeft,
  ArrowRight,
  Check,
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

  const isReview = step === total;
  const current = data.prompts[step];
  const currentAnswer = answers[step] ?? "";
  const canContinue = currentAnswer.trim().length >= MIN_IDEA_LENGTH;
  const allFilled = answers.every((a) => a.trim().length >= MIN_IDEA_LENGTH);

  const setAnswer = (index: number, value: string) =>
    setAnswers((prev) => prev.map((a, i) => (i === index ? value : a)));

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
            />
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
