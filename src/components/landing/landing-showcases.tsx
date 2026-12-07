"use client";

import { useEffect, useState } from "react";
import QRCode from "qrcode";
import { motion } from "motion/react";
import { ArrowRight, BookOpen, Download, Headphones, KeyRound, Lightbulb, Play, Sparkles, Sprout, Zap } from "lucide-react";
import { cn } from "@/lib/utils";
import { cardVariants } from "@/components/landing/landing-primitives";

/* ------------------------------------------------------------------ */
/* Guided mode                                                         */
/* ------------------------------------------------------------------ */

const MODES = [
  {
    icon: Sprout,
    title: "Guided mode",
    desc: "Share your own ideas first, then AI helps you grow them",
    active: true,
  },
  {
    icon: Zap,
    title: "Quick mode",
    desc: "AI writes it all for you right away",
    active: false,
  },
];

/** Mirrors the in-app "How would you like to work?" toggle, Guided first. */
export function ModeToggleMock() {
  return (
    <div className="rounded-2xl border bg-card p-4 shadow-sm">
      <p className="mb-3 text-sm font-medium">How would you like to work?</p>
      <div className="grid gap-3 sm:grid-cols-2">
        {MODES.map((mode) => (
          <div
            key={mode.title}
            className={cn(
              "rounded-xl border p-3",
              mode.active
                ? "border-primary bg-primary/5 ring-2 ring-primary/30"
                : "bg-background"
            )}
          >
            <div className="flex items-center gap-1.5 font-medium">
              <mode.icon className="h-4 w-4 shrink-0" aria-hidden />
              {mode.title}
            </div>
            <div className="mt-0.5 text-xs text-muted-foreground">{mode.desc}</div>
          </div>
        ))}
      </div>
    </div>
  );
}

const UPGRADES: [string, string][] = [
  ["contact 屋企人", "reach their parents in an emergency"],
  ["偷偷帶電話返學", "sneak a phone in"],
];

/** The heart of Guided mode: a rough student idea growing into exam English. */
export function IdeaGrowthCard() {
  return (
    <div className="rounded-2xl border bg-card p-5 shadow-sm">
      <div className="space-y-1">
        <p className="text-xs font-medium uppercase tracking-wide text-muted-foreground">
          Today&apos;s topic
        </p>
        <p className="font-medium leading-snug">
          Your school is planning to ban mobile phones on campus.
        </p>
      </div>

      <div className="mt-3 space-y-1.5">
        <div className="h-2 w-full overflow-hidden rounded-full bg-primary/20">
          <div className="h-full w-1/2 rounded-full bg-primary" />
        </div>
        <p className="text-xs text-muted-foreground">Question 2 of 4</p>
      </div>

      <div className="mt-4 rounded-xl border-l-4 border-primary bg-primary/5 p-4">
        <p className="mb-1 text-sm text-muted-foreground">
          Great job so far! Let&apos;s keep going.
        </p>
        <p className="text-lg font-semibold leading-snug">
          What problems could the policy cause?
        </p>
      </div>

      <div className="mt-4 rounded-xl border border-emerald-300/60 bg-emerald-50 p-4 dark:border-emerald-500/30 dark:bg-emerald-950/40">
        <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-emerald-700 dark:text-emerald-300">
          Your idea 你的想法
        </p>
        <p className="leading-relaxed">
          好難 contact 屋企人，有急事點算？有學生會偷偷帶電話返學
        </p>
      </div>

      <div className="my-3 flex items-center gap-3 text-emerald-600 dark:text-emerald-400">
        <span className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-400/60 to-transparent" />
        <span className="inline-flex items-center gap-1.5 text-xs font-semibold uppercase tracking-wide">
          <Sparkles className="h-3.5 w-3.5" />
          AI grows it
        </span>
        <span className="h-px flex-1 bg-gradient-to-r from-transparent via-emerald-400/60 to-transparent" />
      </div>

      <div className="rounded-xl border bg-muted/60 p-4">
        <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-muted-foreground">
          How it was developed 如何發展
        </p>
        <p className="mb-1.5 text-xs font-semibold text-emerald-600 dark:text-emerald-400">
          Candidate C
        </p>
        <p className="text-sm leading-relaxed">
          That&apos;s a fair point, although a total ban could backfire. If
          students can&apos;t reach their parents in an emergency, many will simply
          sneak a phone in instead.
        </p>
      </div>

      <div className="mt-3 space-y-1.5 text-xs">
        {UPGRADES.map(([rough, polished]) => (
          <div key={rough} className="flex flex-wrap items-center gap-1.5">
            <span className="rounded-md bg-muted px-2 py-1 text-muted-foreground line-through decoration-rose-400/70">
              {rough}
            </span>
            <ArrowRight className="h-3.5 w-3.5 text-muted-foreground" />
            <span className="rounded-md bg-purple-100 px-2 py-1 font-medium text-purple-800 dark:bg-purple-950/60 dark:text-purple-200">
              {polished}
            </span>
          </div>
        ))}
      </div>

      <div className="mt-3 rounded-lg border border-amber-300/60 bg-amber-50 p-3 dark:border-amber-500/30 dark:bg-amber-950/40">
        <p className="mb-1 flex items-center gap-1.5 text-xs font-medium text-amber-900 dark:text-amber-200">
          <Lightbulb className="h-3.5 w-3.5" />
          Questions to help you think
        </p>
        <ul className="list-disc space-y-0.5 pl-5 text-xs text-amber-900/90 dark:text-amber-100/90">
          <li>Who else would be affected by the ban?</li>
          <li>What could go wrong if phones are not allowed?</li>
        </ul>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Adjust Level                                                        */
/* ------------------------------------------------------------------ */

const LEVELS = [
  {
    key: "simpler",
    label: "Simpler 簡單",
    hint: "Tap to generate",
    cefr: "CEFR A2–B1",
    sample:
      "I don't think the school should ban phones, because students may need to call their parents if something urgent happens.",
    accent: "border-teal-500 text-teal-700 dark:text-teal-300",
  },
  {
    key: "original",
    label: "Original 原版",
    hint: "As first generated",
    cefr: "As generated for you",
    sample:
      "I'd argue against a complete ban, since students may well need to contact their parents if something urgent comes up.",
    accent: "border-slate-400 text-muted-foreground",
  },
  {
    key: "advanced",
    label: "Advanced 進階",
    hint: "Tap to generate",
    cefr: "CEFR B2–C1",
    sample:
      "Were the school to impose an outright ban, it would arguably overlook the fact that students may need to reach their parents at short notice.",
    accent: "border-violet-500 text-violet-700 dark:text-violet-300",
  },
];

/** The same idea at three levels, using the labels from the in-app Adjust Level card. */
export function LevelLadder({ className }: { className?: string }) {
  return (
    <div className={cn("grid gap-4 md:grid-cols-3", className)}>
      {LEVELS.map((level) => {
        const isActive = level.key === "original";
        return (
          <motion.div
            key={level.key}
            variants={cardVariants}
            className="flex flex-col rounded-2xl border bg-card p-4 shadow-sm"
          >
            <div
              className={cn(
                "flex flex-col items-center gap-0.5 rounded-lg border px-3 py-2 text-center",
                isActive
                  ? "border-transparent bg-primary text-primary-foreground"
                  : "border-border bg-background"
              )}
            >
              <span className="font-semibold">{level.label}</span>
              <span className="text-xs font-normal opacity-80">{level.hint}</span>
            </div>
            <div className={cn("mt-4 flex-1 border-l-2 pl-3", level.accent)}>
              <p className="text-[11px] font-semibold uppercase tracking-wide">
                {level.cefr}
              </p>
              <p className="mt-1 text-sm leading-relaxed text-foreground">
                {level.sample}
              </p>
            </div>
          </motion.div>
        );
      })}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Listen anywhere                                                     */
/* ------------------------------------------------------------------ */

const SAMPLE_CODE = "A7K2Q9";

function MockAudioBar() {
  return (
    <div className="flex items-center gap-3 rounded-lg border bg-background px-3 py-2.5">
      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary text-primary-foreground">
        <Play className="ml-0.5 h-4 w-4 fill-current" />
      </span>
      <div className="relative h-1.5 flex-1 rounded-full bg-muted">
        <div className="h-full w-[42%] rounded-full bg-emerald-500" />
        <span className="absolute -top-[5px] left-[42%] h-3 w-3 -translate-x-1/2 rounded-full bg-emerald-500 ring-2 ring-background" />
      </div>
      <span className="shrink-0 font-mono text-xs text-muted-foreground">1:32</span>
    </div>
  );
}

function AudioCardMock() {
  const [qr, setQr] = useState<string | null>(null);

  // A real QR code, so the demo actually opens the public listening page.
  useEffect(() => {
    let cancelled = false;
    QRCode.toDataURL(`${window.location.origin}/listen`, {
      width: 160,
      margin: 1,
      color: { dark: "#000000", light: "#FFFFFF" },
    })
      .then((dataUrl) => {
        if (!cancelled) setQr(dataUrl);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className="rounded-2xl border bg-card shadow-sm">
      <div className="flex items-center justify-between gap-2 border-b px-4 py-3">
        <p className="flex items-center gap-1.5 font-semibold">
          <Headphones className="h-4 w-4 shrink-0" aria-hidden /> Audio 錄音
        </p>
        <span className="inline-flex items-center gap-1 rounded-md border bg-background px-2 py-1 text-xs">
          <Download className="h-3 w-3" />
          Download
        </span>
      </div>
      <div className="space-y-3 p-4">
        <MockAudioBar />
        <div className="flex items-center justify-between gap-3 rounded-md bg-muted px-3 py-2">
          <div className="flex min-w-0 items-center gap-2">
            <KeyRound className="size-4 shrink-0 text-muted-foreground" />
            <span className="shrink-0 text-sm text-muted-foreground">Access Code:</span>
            <span className="text-sm font-mono font-bold tracking-widest">
              {SAMPLE_CODE}
            </span>
          </div>
          {qr && (
            <a
              href="/listen"
              target="_blank"
              rel="noreferrer"
              title="Scan or click to open the listening page"
              className="shrink-0 rounded bg-white p-0.5"
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={qr}
                alt="QR code linking to the public listening page"
                width={56}
                height={56}
                className="size-14"
              />
            </a>
          )}
        </div>
      </div>
    </div>
  );
}

const PHONE_LEVELS: [string, string][] = [
  ["Simpler", "簡單"],
  ["Original", "原版"],
  ["Advanced", "進階"],
];

/** The public /listen page as seen on a phone after scanning the QR code. */
function PhoneMock() {
  return (
    <div className="mx-auto w-full max-w-[270px] rounded-[2rem] border-4 border-slate-800 bg-white shadow-xl dark:border-slate-600 dark:bg-slate-950">
      <div className="mx-auto mt-2 h-1.5 w-16 rounded-full bg-slate-800 dark:bg-slate-600" />
      <div className="space-y-3 p-4 pt-3">
        <p className="flex items-center justify-center gap-1.5 text-center text-sm font-bold text-slate-900 dark:text-slate-50">
          <Headphones className="h-4 w-4 shrink-0" aria-hidden /> Listen to Discussion
        </p>
        <div className="flex gap-2">
          <span className="flex-1 rounded-md border bg-white px-2 py-1.5 text-center font-mono text-xs font-bold tracking-widest text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-50">
            {SAMPLE_CODE}
          </span>
          <span className="rounded-md bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-white dark:bg-slate-50 dark:text-slate-900">
            Listen
          </span>
        </div>
        <div className="rounded-lg border bg-slate-50 p-3 dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-2 text-xs font-semibold text-slate-900 dark:text-slate-50">
            Should mobile phones be banned in school?
          </p>
          <div className="flex items-center gap-2">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-slate-900 text-white dark:bg-slate-50 dark:text-slate-900">
              <Play className="ml-px h-3 w-3 fill-current" />
            </span>
            <div className="h-1 flex-1 rounded-full bg-slate-200 dark:bg-slate-700">
              <div className="h-full w-1/3 rounded-full bg-slate-900 dark:bg-slate-50" />
            </div>
          </div>
          <div className="mt-3 grid grid-cols-3 gap-1">
            {PHONE_LEVELS.map(([en, zh], i) => (
              <span
                key={en}
                className={cn(
                  "rounded-md border px-1 py-1 text-center text-[9px] font-medium leading-tight",
                  i === 1
                    ? "border-transparent bg-slate-900 text-white dark:bg-slate-50 dark:text-slate-900"
                    : "border-slate-300 text-slate-700 dark:border-slate-600 dark:text-slate-300"
                )}
              >
                <span className="block">{en}</span>
                <span className="block">{zh}</span>
              </span>
            ))}
          </div>
        </div>
        <div className="rounded-lg border bg-slate-50 p-3 text-xs dark:border-slate-700 dark:bg-slate-900">
          <p className="mb-1 font-semibold text-blue-700 dark:text-blue-300">
            Candidate A
          </p>
          <p className="leading-relaxed text-slate-700 dark:text-slate-300">
            To begin with, I think a ban would help us concentrate in lessons…
          </p>
        </div>
        <div className="flex items-center justify-center gap-1.5 rounded-lg bg-gradient-to-br from-indigo-500 to-purple-600 p-3 text-center text-xs font-bold text-white">
          <BookOpen className="h-3.5 w-3.5 shrink-0" aria-hidden /> Study Notes 學習筆記
        </div>
      </div>
      <div className="mx-auto mb-2 mt-1 h-1 w-24 rounded-full bg-slate-800 dark:bg-slate-600" />
    </div>
  );
}

export function ListenShowcase() {
  return (
    <div className="grid items-center gap-6 sm:grid-cols-[1.15fr_0.85fr]">
      <AudioCardMock />
      <PhoneMock />
    </div>
  );
}
