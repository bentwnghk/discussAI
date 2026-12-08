"use client";

import { useEffect, useState, type ReactNode } from "react";
import QRCode from "qrcode";
import { Flame, Lightbulb, Lock, Star, Zap } from "lucide-react";
import { starsFor } from "@/lib/worksheet/practice";
import { cn } from "@/lib/utils";
import type { WorksheetExercise } from "@/types";

/**
 * Parts the landing page's mockups are built from. Each one copies a piece of
 * the app — a star rating, a word tile, the frame of a phone — with the light
 * theme's colours pinned, so the mockup stays a picture of the product
 * whatever theme the page is in. The app's faces come from its own font
 * variables: Inter for the interface, Poppins for its headings.
 */

export const mockApp = "font-sans text-neutral-900";
export const mockHeading = "font-heading";

/** The candidates as the transcript and the games colour them. */
export const SPEAKER_ROW: Record<string, string> = {
  "Candidate A": "bg-blue-50 border-l-blue-400",
  "Candidate B": "bg-yellow-50 border-l-yellow-400",
  "Candidate C": "bg-green-50 border-l-green-400",
  "Candidate D": "bg-pink-50 border-l-pink-400",
  Speaker: "bg-indigo-50 border-l-indigo-400",
};

export const SPEAKER_STYLE: Record<string, string> = {
  "Candidate A": "bg-blue-100 text-blue-800",
  "Candidate B": "bg-yellow-100 text-yellow-800",
  "Candidate C": "bg-green-100 text-green-800",
  "Candidate D": "bg-pink-100 text-pink-800",
  Speaker: "bg-indigo-100 text-indigo-800",
};

/** The colour of each online game, as `ACCENTS` in the practice hub gives them. */
export const ACCENTS: Record<
  WorksheetExercise,
  { bg: string; soft: string; text: string; ring: string; solid: string }
> = {
  blanks: {
    bg: "bg-sky-500",
    soft: "bg-sky-50",
    text: "text-sky-700",
    ring: "ring-sky-300",
    solid: "bg-sky-600 text-white",
  },
  scramble: {
    bg: "bg-violet-500",
    soft: "bg-violet-50",
    text: "text-violet-700",
    ring: "ring-violet-300",
    solid: "bg-violet-600 text-white",
  },
  matching: {
    bg: "bg-pink-500",
    soft: "bg-pink-50",
    text: "text-pink-700",
    ring: "ring-pink-300",
    solid: "bg-pink-600 text-white",
  },
};

/** The card the app wraps every panel in. */
export const mockCard = "rounded-xl bg-white py-4 ring-1 ring-neutral-900/10";
export const mockCardTitle = cn(mockHeading, "flex items-center gap-2 text-base leading-snug font-medium");

/** Three stars, filled to `count`: the app's own `Stars`. */
export function MockStars({ count, size = "size-5", className }: { count: number; size?: string; className?: string }) {
  return (
    <span className={cn("inline-flex", className)}>
      {[1, 2, 3].map((n) => (
        <Star
          key={n}
          className={cn(size, n <= count ? "fill-amber-400 text-amber-400" : "fill-transparent text-neutral-300")}
        />
      ))}
    </span>
  );
}

/** A best score as the hub and the report show it: its stars and its percentage. */
export function MockScore({ percent, size = "size-4", className }: { percent: number; size?: string; className?: string }) {
  return (
    <span className={cn("inline-flex items-center gap-1 tabular-nums", className)}>
      <MockStars count={starsFor(percent)} size={size} />
      {percent}%
    </span>
  );
}

/** The XP and streak chips at the top of every game. */
export function MockScoreChips({ xp, streak, className }: { xp: number; streak: number; className?: string }) {
  return (
    <div className={cn("flex shrink-0 items-center gap-1.5 text-sm font-bold", className)}>
      <span className="flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-1 text-amber-800">
        <Zap className="size-4" />
        {xp}
      </span>
      <span
        className={cn(
          "flex items-center gap-1 rounded-full px-2.5 py-1",
          streak >= 3 ? "bg-orange-100 text-orange-700" : "bg-neutral-100 text-neutral-500"
        )}
      >
        <Flame className="size-4" />
        {streak}
      </span>
    </div>
  );
}

/** A word of Sentence Builder, as a tile: right ones go green, wrong ones red. */
export function MockTile({
  children,
  state,
  className,
}: {
  children: ReactNode;
  state?: "ok" | "bad";
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex rounded-xl border-2 border-b-4 bg-white px-3 py-1.5 text-base leading-6 font-semibold shadow-sm",
        state === "ok" && "border-emerald-500 bg-emerald-50 text-emerald-800",
        state === "bad" && "border-rose-500 bg-rose-50 text-rose-800",
        !state && "border-violet-300",
        className
      )}
    >
      {children}
    </span>
  );
}

/** A blank of Listen & Fill: one the student got right, or one still to type. */
export function MockBlank({
  answer,
  solved = false,
  className,
}: {
  answer: string;
  solved?: boolean;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "mx-1 inline-block rounded-lg border-2 border-b-4 bg-white px-2 py-0.5 text-center font-bold",
        solved ? "border-emerald-500 bg-emerald-50 text-emerald-800" : "border-sky-500 ring-2 ring-sky-500/25",
        className
      )}
      style={{ width: `${Math.max(answer.length, 4) + 2}ch` }}
    >
      {solved ? answer : "\u00a0"}
    </span>
  );
}

type ButtonLook = "primary" | "outline" | "ghost" | "game";
type ButtonSize = "sm" | "default" | "md" | "xl";

const BUTTON_LOOK: Record<ButtonLook, string> = {
  primary: "bg-neutral-900 text-white",
  outline: "border border-neutral-200 bg-white text-neutral-900",
  ghost: "text-neutral-900",
  // A solid colour the game gives its main button.
  game: "text-white",
};
const BUTTON_SIZE: Record<ButtonSize, string> = {
  sm: "h-7 gap-1 rounded-lg px-2.5 text-[0.8rem] [&_svg]:size-3",
  default: "h-8 gap-1.5 rounded-lg px-2.5 text-sm",
  md: "h-10 gap-2 rounded-lg px-4 text-sm",
  xl: "h-11 gap-1.5 rounded-lg px-6 text-base font-bold",
};

/** A button as the app draws it; a span, because a mockup has nothing to press. */
export function MockButton({
  look = "primary",
  size = "default",
  tone,
  disabled = false,
  className,
  children,
}: {
  look?: ButtonLook;
  size?: ButtonSize;
  /** A Tailwind background for the "game" look. */
  tone?: string;
  disabled?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <span
      className={cn(
        "inline-flex shrink-0 items-center justify-center whitespace-nowrap font-medium [&_svg]:size-4 [&_svg]:shrink-0",
        BUTTON_LOOK[look],
        BUTTON_SIZE[size],
        look === "game" && tone,
        disabled && "opacity-50",
        className
      )}
    >
      {children}
    </span>
  );
}

/** A hint button: amber, and saying how many are left. */
export function MockHintButton({ left }: { left: number }) {
  return (
    <span className="inline-flex h-10 shrink-0 items-center gap-1.5 rounded-lg border-2 border-amber-300 bg-amber-50 px-3 text-sm font-medium text-amber-900">
      <Lightbulb className="size-4" />
      {left <= 0 ? "No hints left" : `Hint (${left} left)`}
    </span>
  );
}

type Tone = "good" | "bad" | "hint" | "info";

const FEEDBACK_TONE: Record<Tone, string> = {
  good: "border-emerald-300 bg-emerald-50 text-emerald-950",
  bad: "border-rose-300 bg-rose-50 text-rose-950",
  hint: "border-amber-300 bg-amber-50 text-amber-950",
  info: "border-neutral-200 bg-neutral-100 text-neutral-900",
};

/** The card under an answer: the verdict, and what the AI tutor makes of it. */
export function MockFeedback({
  tone,
  title,
  detail,
  message,
  chinese,
  className,
}: {
  tone: Tone;
  title: string;
  detail?: ReactNode;
  message?: string;
  chinese?: string;
  className?: string;
}) {
  return (
    <div className={cn("space-y-2 rounded-2xl border-2 p-4 text-sm", FEEDBACK_TONE[tone], className)}>
      <p className="text-base font-bold">{title}</p>
      {detail && <p className="font-medium">{detail}</p>}
      {message && (
        <div className="space-y-1">
          <p className="leading-relaxed">{message}</p>
          {chinese && <p className="opacity-80">{chinese}</p>}
        </div>
      )}
    </div>
  );
}

/** A phone as the practice games are played on: 412 by 880, with room for the status bar. */
export function PhoneFrame({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <div
      className={cn(
        "relative h-[880px] w-[412px] rounded-[3.2rem] bg-neutral-900 p-2 shadow-[0_50px_100px_-30px_rgb(8_16_32/0.8)] ring-1 ring-white/25",
        className
      )}
    >
      <div className="relative h-full w-full overflow-hidden rounded-[2.7rem] bg-white">
        <span aria-hidden className="absolute top-2.5 left-1/2 z-10 h-6 w-24 -translate-x-1/2 rounded-full bg-neutral-900" />
        <div aria-hidden className="flex h-12 items-center justify-between px-8 pt-2 text-sm font-semibold text-neutral-900">
          <span>9:41</span>
          <span className="flex items-center gap-1.5">
            <span className="flex items-end gap-0.5">
              <i className="block h-1.5 w-0.5 rounded-sm bg-neutral-900" />
              <i className="block h-2 w-0.5 rounded-sm bg-neutral-900" />
              <i className="block h-2.5 w-0.5 rounded-sm bg-neutral-900" />
              <i className="block h-3 w-0.5 rounded-sm bg-neutral-900" />
            </span>
            <span className="block h-3 w-3 rounded-[3px] border border-neutral-900 p-px">
              <i className="block h-full w-full rounded-[1px] bg-neutral-900" />
            </span>
          </span>
        </div>
        <div className="px-4 pt-2 pb-8">{children}</div>
      </div>
    </div>
  );
}

/** A browser window, for the pages of the app that are not a phone's. */
export function BrowserFrame({
  address,
  children,
  className,
}: {
  address: string;
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "overflow-hidden rounded-2xl bg-white text-neutral-900 shadow-[0_40px_90px_-30px_rgb(8_16_32/0.6)] ring-1 ring-neutral-900/10",
        className
      )}
    >
      <div className="flex items-center gap-3 border-b border-neutral-200 bg-neutral-100 px-4 py-2.5">
        <span aria-hidden className="flex gap-1.5">
          <i className="size-3 rounded-full bg-[#ff5f57]" />
          <i className="size-3 rounded-full bg-[#febc2e]" />
          <i className="size-3 rounded-full bg-[#28c840]" />
        </span>
        <span className="flex h-7 min-w-0 flex-1 items-center justify-center gap-1.5 rounded-md border border-neutral-200 bg-white px-3 font-label text-xs text-neutral-500">
          <Lock className="size-3 shrink-0" />
          <span className="truncate">{address}</span>
        </span>
      </div>
      {children}
    </div>
  );
}

/* QR codes -------------------------------------------------------------- */

const qrCache = new Map<string, Promise<string>>();

function qrFor(text: string): Promise<string> {
  let pending = qrCache.get(text);
  if (!pending) {
    pending = QRCode.toDataURL(text, {
      width: 160,
      margin: 1,
      color: { dark: "#000000", light: "#FFFFFF" },
    });
    qrCache.set(text, pending);
  }
  return pending;
}

/** A real QR code as a data URL, drawn in the browser; null until it is ready. */
export function useQr(text: string): string | null {
  const [qr, setQr] = useState<string | null>(null);
  useEffect(() => {
    let cancelled = false;
    qrFor(text)
      .then((dataUrl) => {
        if (!cancelled) setQr(dataUrl);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [text]);
  return qr;
}

/** The address a session's QR code encodes: the public listening page for its code. */
export function listenUrl(code: string): string {
  return `/listen?code=${encodeURIComponent(code)}`;
}
