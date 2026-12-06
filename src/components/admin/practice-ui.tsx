"use client";

import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { ArrowDown, ArrowUp, ArrowUpDown, Inbox, Play } from "lucide-react";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Card, CardAction, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Stars } from "@/components/practice/practice-ui";
import { cn } from "@/lib/utils";
import { starsFor } from "@/lib/worksheet/practice";
import { bandOf, type Band, type SortState } from "@/lib/worksheet/report-stats";
import type { TooltipPayload, TooltipPayloadEntry } from "recharts";
import type { ContentLevel, WorksheetExercise } from "@/types";

/* Colours ------------------------------------------------------------------- */

// The colours of the games (see ACCENTS in src/components/practice/practice-ui.tsx),
// as SVG paints them. They are Tailwind's 500 shades.
export const EXERCISE_COLOR: Record<WorksheetExercise, string> = {
  blanks: "#0ea5e9",
  scramble: "#8b5cf6",
  matching: "#ec4899",
};

// Session versions, cool for the easiest and warm for the hardest.
export const LEVEL_COLOR: Record<ContentLevel, string> = {
  simpler: "#14b8a6",
  original: "#6366f1",
  advanced: "#f97316",
};

export const BAND_COLOR: Record<Band, string> = {
  needs: "#f43f5e",
  developing: "#f59e0b",
  good: "#0ea5e9",
  excellent: "#10b981",
};

/** A pill's background and text for a score in each band. */
export const BAND_TINT: Record<Band, string> = {
  needs: "bg-rose-50 text-rose-700 dark:bg-rose-950/60 dark:text-rose-300",
  developing: "bg-amber-50 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300",
  good: "bg-sky-50 text-sky-700 dark:bg-sky-950/60 dark:text-sky-300",
  excellent: "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300",
};

export const LEVEL_LABEL: Record<ContentLevel, string> = {
  simpler: "Simpler",
  original: "Original",
  advanced: "Advanced",
};

/** A session version's chip and its dot, in colours that read on both themes. */
export const LEVEL_STYLE: Record<ContentLevel, { badge: string; dot: string }> = {
  simpler: {
    badge: "border-teal-300 text-teal-700 dark:border-teal-800 dark:text-teal-300",
    dot: "bg-teal-500",
  },
  original: {
    badge: "border-indigo-300 text-indigo-700 dark:border-indigo-800 dark:text-indigo-300",
    dot: "bg-indigo-500",
  },
  advanced: {
    badge: "border-orange-300 text-orange-700 dark:border-orange-800 dark:text-orange-300",
    dot: "bg-orange-500",
  },
};

/** A session version as a small chip. */
export function LevelBadge({ level }: { level: ContentLevel }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap",
        LEVEL_STYLE[level].badge
      )}
    >
      <span className={cn("size-1.5 rounded-full", LEVEL_STYLE[level].dot)} aria-hidden />
      {LEVEL_LABEL[level]}
    </span>
  );
}

/* Small parts --------------------------------------------------------------- */

export interface SegmentedOption<T extends string> {
  value: T;
  /** The option's text, and what screen readers say. */
  label: string;
  icon?: LucideIcon;
  /** The tooltip, which stands in for a label that is hidden on a narrow card. */
  title?: string;
  /** Offered but greyed out, with `title` saying why. */
  disabled?: boolean;
}

/** A choice between a few options, as one compact control. */
export function Segmented<T extends string>({
  label,
  value,
  onChange,
  options,
  collapseTo,
  className,
}: {
  label: string;
  value: T | "";
  onChange: (value: T) => void;
  options: readonly SegmentedOption<T>[];
  /**
   * The container-query class from which the labels show, such as
   * `@md:not-sr-only`; narrower than that, only the icons are seen.
   */
  collapseTo?: string;
  className?: string;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className={cn("inline-flex items-center gap-0.5 rounded-lg bg-muted p-0.5", className)}
    >
      {options.map((option) => {
        const selected = option.value === value;
        return (
          <button
            key={option.value}
            type="button"
            aria-pressed={selected}
            title={option.title}
            disabled={option.disabled}
            onClick={() => onChange(option.value)}
            className={cn(
              "inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50 disabled:cursor-not-allowed disabled:opacity-40",
              selected
                ? "bg-background text-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground"
            )}
          >
            {option.icon && <option.icon className="size-3.5" aria-hidden />}
            <span
              className={cn(
                option.icon && collapseTo && "sr-only",
                option.icon && collapseTo
              )}
            >
              {option.label}
            </span>
          </button>
        );
      })}
    </div>
  );
}

/** One value of a filter: on or off, with "all" as the alternative. */
export function FilterChip({
  active,
  color,
  onClick,
  children,
}: {
  active: boolean;
  /** The colour dot of a value that has one. */
  color?: string;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={cn(
        "inline-flex h-7 items-center gap-1.5 rounded-full border px-3 text-xs font-medium whitespace-nowrap transition-colors outline-none focus-visible:ring-2 focus-visible:ring-ring/50",
        active
          ? "border-transparent bg-primary text-primary-foreground"
          : "border-border bg-background text-muted-foreground hover:bg-muted hover:text-foreground"
      )}
    >
      {color && <span className="size-2 rounded-full" style={{ backgroundColor: color }} aria-hidden />}
      {children}
    </button>
  );
}

/** A score as a percentage, tinted by how good it is. */
export function ScorePill({
  percent,
  stars = false,
  className,
}: {
  percent: number;
  /** Show the stars the score earns. */
  stars?: boolean;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold tabular-nums",
        BAND_TINT[bandOf(percent)],
        className
      )}
    >
      {stars && <Stars count={starsFor(percent)} size="size-3" />}
      {percent}%
    </span>
  );
}

/** A thin bar filled to `percent`. */
export function MiniBar({
  percent,
  color,
  className,
}: {
  percent: number;
  color: string;
  className?: string;
}) {
  return (
    <span
      className={cn("block h-1.5 w-16 overflow-hidden rounded-full bg-muted", className)}
      aria-hidden
    >
      <span
        className="block h-full rounded-full transition-[width] duration-500"
        style={{ width: `${Math.min(Math.max(percent, 0), 100)}%`, backgroundColor: color }}
      />
    </span>
  );
}

/** How one student did on one exercise: their best score, a run in progress, or nothing yet. */
export function ExerciseScore({
  exercise,
  percent,
  paused = false,
}: {
  exercise: WorksheetExercise;
  percent: number | null;
  paused?: boolean;
}) {
  if (percent !== null) {
    return (
      <span className="inline-flex flex-col gap-1">
        <ScorePill percent={percent} />
        <MiniBar percent={percent} color={EXERCISE_COLOR[exercise]} />
      </span>
    );
  }
  if (paused) {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-xs font-medium whitespace-nowrap text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
        <Play className="size-3" aria-hidden />
        In progress
      </span>
    );
  }
  return <span className="text-xs text-muted-foreground/70">Not played</span>;
}

// Backgrounds for student avatars, picked by a hash of the student's id.
const AVATAR_TINTS = [
  "bg-indigo-100 text-indigo-700 dark:bg-indigo-950 dark:text-indigo-300",
  "bg-sky-100 text-sky-700 dark:bg-sky-950 dark:text-sky-300",
  "bg-emerald-100 text-emerald-700 dark:bg-emerald-950 dark:text-emerald-300",
  "bg-amber-100 text-amber-800 dark:bg-amber-950 dark:text-amber-300",
  "bg-pink-100 text-pink-700 dark:bg-pink-950 dark:text-pink-300",
  "bg-violet-100 text-violet-700 dark:bg-violet-950 dark:text-violet-300",
];

/** The first letters of a name, or of the email when there is no name. */
export function initials(name: string | null, email: string | null): string {
  const words = (name ?? "").trim().split(/\s+/).filter(Boolean);
  if (words.length > 0) {
    return words
      .slice(0, 2)
      .map((word) => word[0]!.toUpperCase())
      .join("");
  }
  return (email ?? "?").slice(0, 2).toUpperCase();
}

/** A student's initials on a background chosen by who they are, so rows are told apart. */
export function StudentAvatar({
  name,
  email,
  seed,
  size = "sm",
  className,
}: {
  name: string | null;
  email: string | null;
  seed: string;
  size?: "sm" | "default" | "lg";
  className?: string;
}) {
  let hash = 0;
  for (const char of seed) hash = (hash * 31 + char.charCodeAt(0)) >>> 0;
  return (
    <Avatar size={size} className={className}>
      <AvatarFallback
        className={cn(
          "font-semibold uppercase",
          AVATAR_TINTS[hash % AVATAR_TINTS.length]
        )}
      >
        {initials(name, email)}
      </AvatarFallback>
    </Avatar>
  );
}

/** A student's place in the order: a medal for the first three, a number after that. */
export function RankBadge({ rank }: { rank: number }) {
  return (
    <span
      aria-label={`Rank ${rank}`}
      className={cn(
        "inline-flex size-6 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums",
        rank === 1 && "bg-amber-100 text-amber-800 dark:bg-amber-950/60 dark:text-amber-300",
        rank === 2 && "bg-slate-200 text-slate-700 dark:bg-slate-700 dark:text-slate-200",
        rank === 3 && "bg-orange-100 text-orange-800 dark:bg-orange-950/60 dark:text-orange-300",
        rank > 3 && "bg-muted text-muted-foreground"
      )}
    >
      {rank}
    </span>
  );
}

/** A table heading that sorts by its column; reversed when clicked again. */
export function SortHeader({
  label,
  sortKey,
  sort,
  onSort,
  className,
}: {
  label: string;
  sortKey: string;
  sort: SortState<string>;
  onSort: (key: string) => void;
  className?: string;
}) {
  const active = sort.key === sortKey;
  return (
    <th
      className={cn("p-3 text-left font-medium whitespace-nowrap", className)}
      aria-sort={active ? (sort.desc ? "descending" : "ascending") : "none"}
    >
      <button
        type="button"
        onClick={() => onSort(sortKey)}
        className={cn(
          "inline-flex items-center gap-1 rounded outline-none transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50",
          active ? "text-foreground" : "text-muted-foreground"
        )}
      >
        {label}
        {active ? (
          sort.desc ? (
            <ArrowDown className="size-3" aria-hidden />
          ) : (
            <ArrowUp className="size-3" aria-hidden />
          )
        ) : (
          <ArrowUpDown className="size-3 opacity-50" aria-hidden />
        )}
      </button>
    </th>
  );
}

/* Charts -------------------------------------------------------------------- */

/** What a chart's tooltip says: a title and one line per series. */
export function TooltipFrame({ title, rows }: { title: string; rows: TooltipRow[] }) {
  return (
    <div className="rounded-lg border bg-popover px-3 py-2 text-xs text-popover-foreground shadow-md">
      <p className="mb-1 font-semibold">{title}</p>
      {rows.length > 0 && (
        <ul className="space-y-0.5">
          {rows.map((row) => (
            <li key={row.name} className="flex items-center justify-between gap-4">
              <span className="flex items-center gap-1.5 text-muted-foreground">
                {row.color && (
                  <span className="size-2 rounded-full" style={{ backgroundColor: row.color }} aria-hidden />
                )}
                {row.name}
              </span>
              <span className="font-semibold tabular-nums">{row.value}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export interface TooltipRow {
  color?: string;
  name: string;
  value: string;
}

/** The data of the entry recharts is describing; an empty object without an entry. */
export function tooltipData<T extends object = Record<string, unknown>>(
  entry: TooltipPayloadEntry | undefined
): T {
  if (!entry || typeof entry.payload !== "object" || entry.payload === null) return {} as T;
  return entry.payload as T;
}

/** The entries of a tooltip that carry a value. */
export function tooltipEntries(payload: TooltipPayload | undefined): TooltipPayloadEntry[] {
  return (payload ?? []).filter((entry) => entry.value !== undefined && entry.value !== null);
}

/**
 * A chart in a card, with its title, a way to switch how it is drawn, and a
 * note when it is empty. The card is a query container, so what is in it can
 * follow the card's own width: the grid gives each card a different share.
 */
export function ChartCard({
  title,
  description,
  summary,
  action,
  empty,
  children,
  className,
}: {
  title: string;
  description: string;
  /** The chart's figures in words, for screen readers. */
  summary?: string;
  action?: ReactNode;
  /** Shown instead of the chart when there is nothing to draw. */
  empty?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Card className={cn("@container", className)}>
      <CardHeader className="border-b">
        <CardTitle>{title}</CardTitle>
        <CardDescription className="text-xs">{description}</CardDescription>
        {action && <CardAction>{action}</CardAction>}
      </CardHeader>
      <CardContent className="pt-4">
        {summary && <p className="sr-only">{summary}</p>}
        {empty ? (
          <div className="flex h-56 items-center justify-center text-center text-sm text-muted-foreground">
            {empty}
          </div>
        ) : (
          children
        )}
      </CardContent>
    </Card>
  );
}

/** Nothing to show, said plainly. */
export function EmptyNote({
  icon: Icon = Inbox,
  title,
  children,
  className,
}: {
  icon?: LucideIcon;
  title: string;
  children?: ReactNode;
  className?: string;
}) {
  return (
    <div className={cn("flex flex-col items-center justify-center gap-2 py-10 text-center", className)}>
      <span className="flex size-12 items-center justify-center rounded-full bg-muted text-muted-foreground">
        <Icon className="size-6" aria-hidden />
      </span>
      <p className="text-sm font-medium">{title}</p>
      {children && (
        <div className="max-w-sm text-sm text-muted-foreground [&_button]:mt-3">{children}</div>
      )}
    </div>
  );
}

/** The shape of the report while it loads. */
export function PracticeSkeleton() {
  return (
    <div className="space-y-4" aria-busy="true">
      <span className="sr-only">Loading the practice report…</span>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {Array.from({ length: 6 }, (_, index) => (
          <div key={index} className="h-[108px] animate-pulse rounded-xl bg-muted/60" />
        ))}
      </div>
      <div className="grid gap-4 lg:grid-cols-12">
        <div className="h-80 animate-pulse rounded-xl bg-muted/60 lg:col-span-5" />
        <div className="h-80 animate-pulse rounded-xl bg-muted/60 lg:col-span-7" />
        <div className="h-80 animate-pulse rounded-xl bg-muted/60 lg:col-span-7" />
        <div className="h-80 animate-pulse rounded-xl bg-muted/60 lg:col-span-5" />
      </div>
    </div>
  );
}
