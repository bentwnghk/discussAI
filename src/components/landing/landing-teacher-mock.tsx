"use client";

import type { ReactNode } from "react";
import {
  ArrowDown,
  ArrowUpDown,
  Award,
  CalendarRange,
  ChartColumn,
  ChartPie,
  CircleDot,
  Coins,
  Download,
  Gamepad2,
  Gauge,
  History,
  LayoutDashboard,
  ListChecks,
  LogIn,
  Pause,
  Rows3,
  Search,
  ShieldCheck,
  ShoppingCart,
  SlidersHorizontal,
  Target,
  Trophy,
  User,
  Users,
  Zap,
  type LucideIcon,
} from "lucide-react";
import { EXERCISE_LABELS, starsFor } from "@/lib/worksheet/practice";
import { cn } from "@/lib/utils";
import { BrowserFrame, MockStars, mockApp, mockHeading } from "@/components/landing/landing-mocks";
import {
  GAMES,
} from "@/components/landing/landing-practice-mocks";
import {
  SAMPLE_BANDS,
  SAMPLE_REPORT,
  SAMPLE_STUDENTS,
  rankTitle,
  type Band,
  type SampleStudent,
} from "@/components/landing/landing-sample";
import type { ContentLevel, WorksheetExercise } from "@/types";

/**
 * A preview of the admin dashboard's Practice tab: what a teacher sees of
 * every student's online practice. It follows `admin/practice-report.tsx`,
 * `practice-overview.tsx` and `practice-tables.tsx`, with the report's own
 * switch between its three views left live.
 */

export type ReportView = "overview" | "students" | "scores";

const VIEWS: { value: ReportView; label: string; icon: LucideIcon }[] = [
  { value: "overview", label: "Overview", icon: LayoutDashboard },
  { value: "students", label: "Students", icon: Users },
  { value: "scores", label: "Scores", icon: ListChecks },
];

/** The site header's links, as a teacher sees them on a large screen. */
const NAV: [LucideIcon, string][] = [
  [Users, "Group Discussion"],
  [User, "Individual Response"],
  [History, "History"],
  [Coins, "128 Credits"],
];

/* Colours, as `practice-ui.tsx` defines them -------------------------------- */

const EXERCISE_COLOR: Record<WorksheetExercise, string> = { blanks: "#0ea5e9", scramble: "#8b5cf6", matching: "#ec4899" };
const LEVEL_COLOR: Record<ContentLevel, string> = { simpler: "#14b8a6", original: "#6366f1", advanced: "#f97316" };
const LEVEL_LABEL: Record<ContentLevel, string> = { simpler: "Simpler", original: "Original", advanced: "Advanced" };
const LEVEL_BADGE: Record<ContentLevel, string> = {
  simpler: "border-teal-300 text-teal-700",
  original: "border-indigo-300 text-indigo-700",
  advanced: "border-orange-300 text-orange-700",
};
const LEVEL_DOT: Record<ContentLevel, string> = { simpler: "bg-teal-500", original: "bg-indigo-500", advanced: "bg-orange-500" };

const BANDS: { id: Band; label: string; range: string; color: string; tint: string }[] = [
  { id: "needs", label: "Needs work", range: "below 40%", color: "#f43f5e", tint: "bg-rose-50 text-rose-700" },
  { id: "developing", label: "Developing", range: "40–69%", color: "#f59e0b", tint: "bg-amber-50 text-amber-800" },
  { id: "good", label: "Good", range: "70–89%", color: "#0ea5e9", tint: "bg-sky-50 text-sky-700" },
  { id: "excellent", label: "Excellent", range: "90–100%", color: "#10b981", tint: "bg-emerald-50 text-emerald-700" },
];

/* Small parts --------------------------------------------------------------- */

const SEGMENT =
  "inline-flex h-7 items-center gap-1.5 rounded-md px-2.5 text-xs font-medium whitespace-nowrap transition-colors outline-none focus-visible:ring-2 focus-visible:ring-neutral-400/50";

/** The app's segmented control: a choice between a few options. */
function Segmented({ options, value }: { options: { label: string; icon?: LucideIcon }[]; value: string }) {
  return (
    <span className="inline-flex items-center gap-0.5 rounded-lg bg-neutral-100 p-0.5">
      {options.map((option) => (
        <span
          key={option.label}
          className={cn(SEGMENT, option.label === value ? "bg-white text-neutral-900 shadow-sm" : "text-neutral-500")}
        >
          {option.icon && <option.icon className="size-3.5" />}
          {option.label}
        </span>
      ))}
    </span>
  );
}

/** A score as a percentage, tinted by its band. */
function ScorePill({ percent, stars = false }: { percent: number; stars?: boolean }) {
  const band = BANDS[starsFor(percent)];
  return (
    <span className={cn("inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-semibold tabular-nums", band.tint)}>
      {stars && <MockStars count={starsFor(percent)} size="size-3" />}
      {percent}%
    </span>
  );
}

/** How a student did on one exercise: their best score, or nothing yet. */
function ExerciseScore({ exercise, percent }: { exercise: WorksheetExercise; percent: number | null }) {
  if (percent === null) return <span className="text-xs text-neutral-500/70">Not played</span>;
  return (
    <span className="inline-flex flex-col gap-1">
      <ScorePill percent={percent} />
      <span className="block h-1.5 w-16 overflow-hidden rounded-full bg-neutral-100">
        <span className="block h-full rounded-full" style={{ width: `${percent}%`, backgroundColor: EXERCISE_COLOR[exercise] }} />
      </span>
    </span>
  );
}

/** A student's place in the order: a medal colour for the first three. */
function RankBadge({ rank }: { rank: number }) {
  return (
    <span
      className={cn(
        "inline-flex size-6 shrink-0 items-center justify-center rounded-full text-xs font-bold tabular-nums",
        rank === 1 && "bg-amber-100 text-amber-800",
        rank === 2 && "bg-neutral-200 text-neutral-700",
        rank === 3 && "bg-orange-100 text-orange-800",
        rank > 3 && "bg-neutral-100 text-neutral-500"
      )}
    >
      {rank}
    </span>
  );
}

const AVATAR_TINTS = [
  "bg-indigo-100 text-indigo-700",
  "bg-sky-100 text-sky-700",
  "bg-emerald-100 text-emerald-700",
  "bg-amber-100 text-amber-800",
  "bg-pink-100 text-pink-700",
  "bg-violet-100 text-violet-700",
];

/** A student's initials, on a background that stays theirs from row to row. */
function StudentAvatar({ name, index }: { name: string; index: number }) {
  const initials = name
    .split(/\s+/)
    .slice(0, 2)
    .map((word) => word[0]?.toUpperCase())
    .join("");
  return (
    <span
      className={cn(
        "flex size-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold uppercase",
        AVATAR_TINTS[index % AVATAR_TINTS.length]
      )}
    >
      {initials}
    </span>
  );
}

function StudentCell({ student, index }: { student: SampleStudent; index: number }) {
  return (
    <span className="flex min-w-[180px] items-center gap-2.5">
      <StudentAvatar name={student.name} index={index} />
      <span className="min-w-0">
        <span className="block truncate text-sm font-medium">{student.name}</span>
        <span className="block truncate text-xs text-neutral-500">{student.email}</span>
      </span>
    </span>
  );
}

/** A bar split into coloured shares. */
function ShareBar({
  segments,
  /** A thicker bar, where it stands as a chart. */
  thick = false,
}: {
  segments: { value: number; color: string }[];
  thick?: boolean;
}) {
  const total = segments.reduce((sum, segment) => sum + segment.value, 0);
  return (
    <span
      aria-hidden
      className={cn("flex flex-1 overflow-hidden rounded-full bg-neutral-100", thick ? "h-[18px]" : "h-1.5")}
    >
      {total > 0 &&
        segments.map((segment, index) =>
          segment.value > 0 ? (
            <span
              key={index}
              className={cn("h-full", thick && "first:rounded-l-sm last:rounded-r-sm")}
              style={{ width: `${(segment.value / total) * 100}%`, backgroundColor: segment.color }}
            />
          ) : null
        )}
    </span>
  );
}

/* Overview ------------------------------------------------------------------ */

const TINTS = {
  indigo: { tile: "bg-indigo-600", wash: "from-indigo-500/15" },
  sky: { tile: "bg-sky-600", wash: "from-sky-500/15" },
  violet: { tile: "bg-violet-600", wash: "from-violet-500/15" },
  amber: { tile: "bg-amber-500", wash: "from-amber-500/15" },
  orange: { tile: "bg-orange-500", wash: "from-orange-500/15" },
  rose: { tile: "bg-rose-500", wash: "from-rose-500/15" },
} as const;

/** A headline number on a card, with a share bar where one says more than the number. */
function Kpi({
  icon: Icon,
  tint,
  label,
  value,
  caption,
  meter,
}: {
  icon: LucideIcon;
  tint: keyof typeof TINTS;
  label: string;
  value: string | number;
  caption: string;
  meter?: ReactNode;
}) {
  return (
    <div className="relative overflow-hidden rounded-xl bg-white py-4 ring-1 ring-neutral-900/10">
      <span
        aria-hidden
        className={cn(
          "pointer-events-none absolute inset-0 bg-gradient-to-br via-transparent to-transparent",
          TINTS[tint].wash
        )}
      />
      <div className="relative space-y-3 px-4">
        <div className="flex items-center gap-2.5">
          <span className={cn("flex size-9 shrink-0 items-center justify-center rounded-xl text-white shadow-sm", TINTS[tint].tile)}>
            <Icon className="size-4.5" />
          </span>
          <p className="text-xs font-medium tracking-wide text-neutral-500 uppercase">{label}</p>
        </div>
        <div>
          <p className={cn(mockHeading, "text-3xl leading-none font-semibold tabular-nums")}>{value}</p>
          <p className="mt-2 min-h-8 text-xs leading-snug text-neutral-500">{caption}</p>
        </div>
        {meter}
      </div>
    </div>
  );
}

function Kpis() {
  const report = SAMPLE_REPORT;
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
      <Kpi
        icon={Users}
        tint="indigo"
        label="Students"
        value={report.students}
        caption={`${report.notStarted} more have a worksheet but no score`}
        meter={
          <ShareBar
            segments={[
              { value: report.students, color: "#6366f1" },
              { value: report.notStarted, color: "#c7d2fe" },
            ]}
          />
        }
      />
      <Kpi icon={Target} tint="sky" label="Best scores" value={report.scores} caption={`across ${report.worksheets} worksheets`} />
      <Kpi
        icon={Gauge}
        tint="violet"
        label="Average score"
        value={`${report.average}%`}
        caption="of every best score"
        meter={
          <ShareBar
            segments={BANDS.map((band) => ({ value: Math.round(SAMPLE_BANDS.overall[band.id]), color: band.color }))}
          />
        }
      />
      <Kpi
        icon={Award}
        tint="amber"
        label="Excellent rate"
        value={`${report.excellentRate}%`}
        caption={`${report.excellent} scores of 90% or more`}
        meter={
          <ShareBar
            segments={[
              { value: report.excellentRate, color: "#f59e0b" },
              { value: 100 - report.excellentRate, color: "#fde68a" },
            ]}
          />
        }
      />
      <Kpi icon={Zap} tint="orange" label="XP earned" value={report.xp.toLocaleString("en-HK")} caption={`by ${report.students} students online`} />
      <Kpi icon={Pause} tint="rose" label="In progress" value={report.inProgress} caption="exercises left part-way" />
    </div>
  );
}

const RINGS = [
  { inner: 0.8, outer: 0.94 },
  { inner: 0.6, outer: 0.74 },
  { inner: 0.4, outer: 0.54 },
];

/** One ring per exercise, filled to the mean best score; the hole holds the overall average. */
function Rings() {
  const size = 240;
  const middle = size / 2;
  return (
    <div className="flex flex-col items-center gap-5 lg:flex-row lg:justify-center lg:gap-6">
      {/* At lg the ring yields (it is an svg, it scales) so the legend keeps its percentages inside the card. */}
      <div className="relative size-60 shrink-0 lg:size-52 lg:shrink">
        <svg viewBox={`0 0 ${size} ${size}`} className="size-full" role="img" aria-label="Average best score by exercise">
          {SAMPLE_REPORT.averages.map((item, index) => {
            const { inner, outer } = RINGS[index];
            const radius = (middle * (inner + outer)) / 2;
            const circumference = 2 * Math.PI * radius;
            const gap = (2 * Math.PI * radius) / 180; // the two degrees recharts leaves between arc ends
            return (
              <g key={item.exercise} transform={`rotate(-89 ${middle} ${middle})`}>
                <circle cx={middle} cy={middle} r={radius} fill="none" stroke="#f5f5f5" strokeWidth={middle * (outer - inner)} />
                <circle
                  cx={middle}
                  cy={middle}
                  r={radius}
                  fill="none"
                  stroke={EXERCISE_COLOR[item.exercise]}
                  strokeWidth={middle * (outer - inner)}
                  strokeLinecap="round"
                  strokeDasharray={`${Math.max(circumference * (item.average / 100) - gap, 0)} ${circumference}`}
                />
              </g>
            );
          })}
        </svg>
        <div aria-hidden className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <p className={cn(mockHeading, "text-3xl leading-none font-semibold tabular-nums")}>{SAMPLE_REPORT.average}%</p>
          <p className="mt-1 text-xs text-neutral-500">overall</p>
        </div>
      </div>
      <ul className="w-full space-y-3 lg:w-auto lg:min-w-52">
        {SAMPLE_REPORT.averages.map((item) => (
          <li key={item.exercise} className="flex items-center gap-3">
            <span aria-hidden className="size-2.5 shrink-0 rounded-full" style={{ backgroundColor: EXERCISE_COLOR[item.exercise] }} />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">{EXERCISE_LABELS[item.exercise]}</span>
              <span className="block text-xs text-neutral-500">
                {item.count} {item.count === 1 ? "score" : "scores"}
              </span>
            </span>
            <span className={cn(mockHeading, "text-lg font-semibold tabular-nums")}>{item.average}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Legend({ items }: { items: { color: string; label: string }[] }) {
  return (
    <ul aria-hidden className="flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-xs">
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <span className="size-2.5 shrink-0 rounded-sm" style={{ backgroundColor: item.color }} />
          <span className="text-neutral-500">{item.label}</span>
        </li>
      ))}
    </ul>
  );
}

/** One bar per exercise, split into the four result bands. */
function BandBars() {
  return (
    <div className="space-y-6">
      <div className="flex flex-col justify-between gap-5" style={{ minHeight: 196 }}>
        {GAMES.map((exercise, index) => (
          <div key={exercise} className="flex items-center gap-3">
            <span className="w-28 shrink-0 text-right text-xs font-medium">{EXERCISE_LABELS[exercise]}</span>
            <ShareBar
              thick
              segments={BANDS.map((band) => ({
                value: SAMPLE_BANDS.byExercise[index][band.id],
                color: band.color,
              }))}
            />
          </div>
        ))}
      </div>
      <Legend items={BANDS.map((band) => ({ color: band.color, label: `${band.label} · ${band.range}` }))} />
    </div>
  );
}

/** A chart in a card, with its title and the switch between two ways of drawing it. */
function ChartCard({
  title,
  description,
  action,
  className,
  children,
}: {
  title: string;
  description: string;
  action: ReactNode;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={cn("rounded-xl bg-white ring-1 ring-neutral-900/10", className)}>
      <div className="flex items-start justify-between gap-3 border-b border-neutral-200 px-4 py-4">
        <div>
          <p className={cn(mockHeading, "text-base leading-snug font-medium")}>{title}</p>
          <p className="text-xs text-neutral-500">{description}</p>
        </div>
        {action}
      </div>
      <div className="p-4">{children}</div>
    </div>
  );
}

function Overview() {
  return (
    <div className="space-y-4">
      <Kpis />
      <div className="hidden gap-4 lg:grid lg:grid-cols-12">
        <ChartCard
          className="lg:col-span-5"
          title="Average score by exercise"
          description="Mean of every student's best result"
          action={<Segmented options={[{ label: "Rings", icon: CircleDot }, { label: "By version", icon: ChartColumn }]} value="Rings" />}
        >
          <Rings />
        </ChartCard>
        <ChartCard
          className="lg:col-span-7"
          title="How students are doing"
          description="Best scores by result band"
          action={<Segmented options={[{ label: "By exercise", icon: Rows3 }, { label: "Overall", icon: ChartPie }]} value="By exercise" />}
        >
          <BandBars />
        </ChartCard>
      </div>
    </div>
  );
}

/* Tables -------------------------------------------------------------------- */

const CELL = "p-3";

function SortHeader({ label, active }: { label: string; active?: boolean }) {
  return (
    <th className={cn(CELL, "text-left font-medium whitespace-nowrap", active ? "text-neutral-900" : "text-neutral-500")}>
      {label}
      {active ? <ArrowDown className="ml-1 inline h-3 w-3 align-[-2px]" /> : <ArrowUpDown className="ml-1 inline h-3 w-3 opacity-50 align-[-2px]" />}
    </th>
  );
}

const ROW = "border-b border-neutral-200 last:border-0";

function StudentsTable() {
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Segmented options={[{ label: "By average" }, { label: "By XP" }, { label: "By scores" }]} value="By average" />
        <p className="text-xs text-neutral-500">
          {SAMPLE_STUDENTS.length} students · {SAMPLE_REPORT.scores} best scores
        </p>
      </div>
      <div className="overflow-hidden rounded-lg border border-neutral-200">
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="border-b border-neutral-200 bg-neutral-50">
              <th className={cn(CELL, "w-12 font-medium text-neutral-500")}>#</th>
              <SortHeader label="Student" />
              {GAMES.map((exercise) => (
                <th key={exercise} className={cn(CELL, "hidden text-left font-medium whitespace-nowrap text-neutral-500 md:table-cell")}>
                  {EXERCISE_LABELS[exercise]}
                  <ArrowUpDown className="ml-1 inline h-3 w-3 opacity-50 align-[-2px]" />
                </th>
              ))}
              <SortHeader label="Average" active />
              <SortHeader label="XP" />
              <th className={cn(CELL, "hidden text-left font-medium whitespace-nowrap text-neutral-500 lg:table-cell")}>
                Last practised
                <ArrowUpDown className="ml-1 inline h-3 w-3 opacity-50 align-[-2px]" />
              </th>
            </tr>
          </thead>
          <tbody>
            {SAMPLE_STUDENTS.map((student, index) => (
              <tr key={student.name} className={ROW}>
                <td className={CELL}>
                  <RankBadge rank={index + 1} />
                </td>
                <td className={CELL}>
                  <StudentCell student={student} index={index} />
                </td>
                {GAMES.map((exercise) => (
                  <td key={exercise} className={cn(CELL, "hidden md:table-cell")}>
                    <ExerciseScore exercise={exercise} percent={student.byExercise[exercise]} />
                  </td>
                ))}
                <td className={cn(CELL, "whitespace-nowrap")}>
                  <span className="inline-flex items-center gap-1.5">
                    <span className={cn(mockHeading, "text-base font-semibold tabular-nums")}>{student.average}%</span>
                    <MockStars count={starsFor(student.average)} size="size-3.5" />
                  </span>
                </td>
                <td className={CELL}>
                  <span className="block tabular-nums">{student.xp.toLocaleString("en-HK")}</span>
                  <span className="mt-0.5 flex items-center gap-1 text-xs text-amber-700">
                    <Trophy className="size-3" />
                    {rankTitle(student.xp)}
                  </span>
                </td>
                <td className={cn(CELL, "hidden whitespace-nowrap text-neutral-500 lg:table-cell")}>{student.lastPlayed}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pagination rows={`1–${SAMPLE_STUDENTS.length} of ${SAMPLE_STUDENTS.length}`} page="1 / 1" />
    </div>
  );
}

const SCORE_ROWS: { student: string; title: string; level: ContentLevel; exercise: WorksheetExercise; percent: number; playedAt: string }[] = [
  { student: "Lee Tai-man", title: "Should mobile phones be banned on campus?", level: "original", exercise: "blanks", percent: 66, playedAt: "5 Dec 2026, 07:51 pm" },
  { student: "Chow Hiu-tung", title: "Should school uniforms be scrapped?", level: "simpler", exercise: "matching", percent: 74, playedAt: "23 Nov 2026, 03:17 pm" },
  { student: "Chan Ka-yi", title: "Is homework worth the time?", level: "advanced", exercise: "scramble", percent: 87, playedAt: "26 Nov 2026, 01:08 pm" },
  { student: "Ng Jun-hei", title: "Should mobile phones be banned on campus?", level: "advanced", exercise: "matching", percent: 96, playedAt: "25 Nov 2026, 01:47 pm" },
  { student: "Wong Sze-ning", title: "Single-use plastics: whose job is it?", level: "original", exercise: "scramble", percent: 86, playedAt: "19 Nov 2026, 06:58 pm" },
  { student: "Tsang Yat-tong", title: "Should school uniforms be scrapped?", level: "simpler", exercise: "blanks", percent: 33, playedAt: "16 Nov 2026, 06:02 pm" },
];

/** The pager under a table: which rows are on the page, and which page it is. */
function Pagination({ rows, page }: { rows: string; page: string }) {
  return (
    <div aria-hidden className="flex items-center justify-between gap-3 text-sm text-neutral-500">
      <span className="flex items-center gap-2">
        Per page
        <span className="inline-flex h-8 items-center gap-2 rounded-lg border border-neutral-200 bg-white px-3 py-1 text-neutral-900">
          20
          <ArrowDown className="size-3.5 opacity-50" />
        </span>
        {rows}
      </span>
      <span className="flex items-center gap-1">
        <span className="inline-flex size-8 items-center justify-center rounded-md text-neutral-400">‹</span>
        <span className="inline-flex size-8 items-center justify-center rounded-md text-xs text-neutral-900">{page}</span>
        <span className="inline-flex size-8 items-center justify-center rounded-md text-neutral-400">›</span>
      </span>
    </div>
  );
}

function ScoresTable() {
  return (
    <div className="space-y-2">
      <p className="text-xs text-neutral-500">{SAMPLE_REPORT.scores} best scores from {SAMPLE_STUDENTS.length} students</p>
      <div className="overflow-hidden rounded-lg border border-neutral-200">
        <table className="w-full border-collapse text-sm">
          <thead>
            <tr className="border-b border-neutral-200 bg-neutral-50">
              <SortHeader label="Student" />
              <SortHeader label="Session" />
              <th className={cn(CELL, "hidden text-left font-medium whitespace-nowrap text-neutral-500 sm:table-cell")}>
                Version
                <ArrowUpDown className="ml-1 inline h-3 w-3 opacity-50 align-[-2px]" />
              </th>
              <SortHeader label="Exercise" />
              <SortHeader label="Score" />
              <th className={cn(CELL, "hidden text-left font-medium whitespace-nowrap text-neutral-900 lg:table-cell")}>
                Played
                <ArrowDown className="ml-1 inline h-3 w-3 align-[-2px]" />
              </th>
            </tr>
          </thead>
          <tbody>
            {SCORE_ROWS.map((row) => {
              const studentIndex = SAMPLE_STUDENTS.findIndex((student) => student.name === row.student);
              return (
                <tr key={`${row.student}:${row.title}:${row.exercise}`} className={ROW}>
                  <td className={CELL}>
                    <StudentCell student={SAMPLE_STUDENTS[studentIndex]} index={studentIndex} />
                  </td>
                  <td className={cn(CELL, "max-w-[300px] text-left font-medium break-words")}>{row.title}</td>
                  <td className={cn(CELL, "hidden whitespace-nowrap sm:table-cell")}>
                    <span className={cn("inline-flex items-center gap-1.5 rounded-full border px-2 py-0.5 text-xs font-medium whitespace-nowrap", LEVEL_BADGE[row.level])}>
                      <span className={cn("size-1.5 rounded-full", LEVEL_DOT[row.level])} />
                      {LEVEL_LABEL[row.level]}
                    </span>
                  </td>
                  <td className={cn(CELL, "whitespace-nowrap")}>
                    <span className="inline-flex items-center gap-1.5">
                      <span aria-hidden className="size-2 shrink-0 rounded-full" style={{ backgroundColor: EXERCISE_COLOR[row.exercise] }} />
                      {EXERCISE_LABELS[row.exercise]}
                    </span>
                  </td>
                  <td className={CELL}>
                    <ScorePill percent={row.percent} stars />
                  </td>
                  <td className={cn(CELL, "hidden whitespace-nowrap text-neutral-500 lg:table-cell")}>{row.playedAt}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <Pagination rows={`1–20 of ${SAMPLE_REPORT.scores}`} page={`1 / ${Math.ceil(SAMPLE_REPORT.scores / 20)}`} />
    </div>
  );
}

/* The dashboard ------------------------------------------------------------- */

function FilterChip({ active, color, children }: { active?: boolean; color?: string; children: ReactNode }) {
  return (
    <span
      className={cn(
        "inline-flex h-7 items-center gap-1.5 rounded-full border px-3 text-xs font-medium whitespace-nowrap",
        active ? "border-transparent bg-neutral-900 text-white" : "border-neutral-200 bg-white text-neutral-500"
      )}
    >
      {color && <span aria-hidden className="size-2 rounded-full" style={{ backgroundColor: color }} />}
      {children}
    </span>
  );
}

function ChipGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex flex-wrap items-center gap-1.5">
      <span className="mr-0.5 text-xs font-medium text-neutral-500">{label}</span>
      {children}
    </div>
  );
}

const OUTLINE_BUTTON =
  "inline-flex h-8 shrink-0 items-center gap-1.5 rounded-lg border border-neutral-200 bg-white px-2.5 text-sm font-medium whitespace-nowrap text-neutral-900 [&_svg]:size-3.5";

/** The admin dashboard with its Practice tab open. `view` is the report's own switch, which stays live here. */
export function TeacherReportMock({
  view,
  onView,
  className,
}: {
  view: ReportView;
  onView: (view: ReportView) => void;
  className?: string;
}) {
  const showActions = view !== "overview";
  return (
    <BrowserFrame address="/admin · Practice" className={className}>
      <div className={cn("bg-white text-sm", mockApp)}>
        <header className="flex h-14 items-center justify-between border-b border-neutral-200 bg-white px-4 sm:px-5">
          <span className="flex items-center gap-2">
            <span className={cn(mockHeading, "text-xl font-bold")}>Mr.🆖 DiscussAI</span>
            <span className="hidden text-sm text-neutral-500 md:inline">HKDSE Oral Practice</span>
          </span>
          <span className="hidden items-center gap-1 lg:flex">
            {NAV.map(([Icon, label]) => (
              <span key={label} className={cn(mockHeading, "flex h-8 items-center gap-2 px-2.5 text-sm")}>
                <Icon className="size-4" />
                {label}
              </span>
            ))}
          </span>
          <span
            aria-hidden
            className="flex size-8 items-center justify-center rounded-full bg-amber-100 text-xs font-medium text-amber-800"
          >
            TC
          </span>
        </header>

        <div className="mx-auto max-w-[1200px] px-4 py-6 sm:px-6">
          <div className="mb-5 flex items-center gap-3">
            <ShieldCheck className="size-6" />
            <h2 className={cn(mockHeading, "text-2xl font-bold")}>Admin Dashboard</h2>
          </div>

          {/* The real tab row scrolls on a narrow screen rather than wrapping. */}
          <div
            aria-hidden
            className="mb-4 flex gap-[3px] overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden"
          >
            {[
              { icon: Coins, label: "Usage", count: 128 },
              { icon: Gamepad2, label: "Practice", count: SAMPLE_REPORT.scores, active: true },
              { icon: ShoppingCart, label: "Purchases", count: 36 },
              { icon: LogIn, label: "Sign-ins", count: 214 },
            ].map(({ icon: Icon, label, count, active }) => (
              <span
                key={label}
                className={cn(
                  "inline-flex h-7 items-center gap-1.5 rounded-md border border-transparent px-2 text-sm font-medium",
                  active ? "bg-white text-neutral-900 shadow-sm" : "text-neutral-500"
                )}
              >
                <Icon className="size-4" />
                {label}
                <span className="ml-1 hidden rounded-md bg-neutral-100 px-1.5 text-xs text-neutral-900 sm:inline-flex">{count}</span>
              </span>
            ))}
          </div>

          <div className="space-y-4">
            <div className="rounded-xl bg-white py-3 ring-1 ring-neutral-900/10">
              <div className="space-y-3 px-4">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="relative min-w-[180px] flex-1">
                    <Search className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-neutral-500" />
                    <span className="flex h-8 w-full items-center rounded-lg border border-neutral-200 pl-9 text-sm text-neutral-500">
                      Search student, email or session title…
                    </span>
                  </span>
                  <span className={cn(OUTLINE_BUTTON, "w-[130px] justify-between sm:w-[150px]")}>
                    <CalendarRange className="text-neutral-500" />
                    All time
                    <span className="text-neutral-500">⌄</span>
                  </span>
                  <span className="ml-auto flex flex-wrap items-center gap-2">
                    <span role="group" aria-label="Practice report view" className="inline-flex items-center gap-0.5 rounded-lg bg-neutral-100 p-0.5">
                      {VIEWS.map((option) => (
                        <button
                          key={option.value}
                          type="button"
                          aria-pressed={view === option.value}
                          onClick={() => onView(option.value)}
                          className={cn(
                            SEGMENT,
                            view === option.value ? "bg-white text-neutral-900 shadow-sm" : "text-neutral-500 hover:text-neutral-900"
                          )}
                        >
                          <option.icon className="size-3.5" />
                          {option.label}
                        </button>
                      ))}
                    </span>
                    {showActions && (
                      <>
                        <span className={OUTLINE_BUTTON}>
                          <Download />
                          Export CSV
                        </span>
                        <span className={OUTLINE_BUTTON}>
                          <SlidersHorizontal />
                          Customise
                        </span>
                      </>
                    )}
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
                  <ChipGroup label="Version">
                    <FilterChip active>All</FilterChip>
                    {(["simpler", "original", "advanced"] as ContentLevel[]).map((level) => (
                      <FilterChip key={level} color={LEVEL_COLOR[level]}>
                        {LEVEL_LABEL[level]}
                      </FilterChip>
                    ))}
                  </ChipGroup>
                  <ChipGroup label="Exercise">
                    <FilterChip active>All</FilterChip>
                    {GAMES.map((exercise) => (
                      <FilterChip key={exercise} color={EXERCISE_COLOR[exercise]}>
                        {EXERCISE_LABELS[exercise]}
                      </FilterChip>
                    ))}
                  </ChipGroup>
                  <span className="ml-auto flex items-center gap-1 text-xs text-neutral-500">
                    Updated {SAMPLE_REPORT.updated} ·
                    <span className="inline-flex items-center gap-1 text-neutral-900">
                      <span className="text-neutral-500">⟳</span> Refresh
                    </span>
                  </span>
                </div>
              </div>
            </div>

            {view === "overview" ? <Overview /> : view === "students" ? <StudentsTable /> : <ScoresTable />}
          </div>
        </div>
      </div>
    </BrowserFrame>
  );
}
