"use client";

import { useId, useMemo, useState, type ReactNode } from "react";
import {
  ArrowRight,
  Award,
  ChartColumn,
  ChartLine,
  ChartPie,
  CircleDot,
  Gauge,
  Pause,
  Rows3,
  Target,
  Users,
  Zap,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  BarStack,
  CartesianGrid,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { TooltipContentProps } from "recharts";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Stars } from "@/components/practice/practice-ui";
import {
  BAND_COLOR,
  ChartCard,
  EXERCISE_COLOR,
  LEVEL_COLOR,
  LEVEL_LABEL,
  RankBadge,
  Segmented,
  StudentAvatar,
  TooltipFrame,
  tooltipData,
  tooltipEntries,
  type SegmentedOption,
} from "@/components/admin/practice-ui";
import type { PracticeOptions } from "@/components/admin/practice-options";
import { EXERCISE_LABELS, starsFor } from "@/lib/worksheet/practice";
import { REPORT_EXERCISES, REPORT_LEVELS } from "@/lib/worksheet/report";
import {
  BANDS,
  GRANULARITIES,
  activitySeries,
  averageByExercise,
  averageByLevel,
  bandBreakdown,
  defaultGranularity,
  granularitiesFor,
  scoreDistribution,
  spanDays,
  summarize,
  type Band,
  type BandShare,
  type DistributionBar,
  type ExerciseAverage,
  type ExerciseByLevel,
  type Granularity,
  type PracticeSummary,
  type ScoreRow,
  type StudentStats,
} from "@/lib/worksheet/report-stats";
import { cn } from "@/lib/utils";
import type { ContentLevel, PracticeReportWorksheet, WorksheetExercise } from "@/types";

/* Shared chart styling ------------------------------------------------------ */

const AXIS = {
  tickLine: false,
  axisLine: false,
  tick: { fill: "var(--muted-foreground)", fontSize: 11 },
};
const GRID = { vertical: false, stroke: "var(--border)" };
const CURSOR = { fill: "var(--muted)", opacity: 0.6 };
/** The colour of the part of a ring or bar that has not been reached. */
const TRACK = "var(--muted)";
const asPercent = (value: unknown): string => (typeof value === "number" ? `${value}%` : "—");

/**
 * From this card width on, a chart toggle shows its labels; narrower, the
 * icons alone (each has a tooltip). The grid gives the cards different shares,
 * so the viewport is no guide to how wide a card is.
 */
const LABELS_FROM = "@md:not-sr-only";

const EXERCISE_CHART_OPTIONS: readonly SegmentedOption<PracticeOptions["exerciseChart"]>[] = [
  { value: "rings", label: "Rings", icon: CircleDot, title: "One ring per exercise" },
  {
    value: "bars",
    label: "By version",
    icon: ChartColumn,
    title: "Bars grouped by session version",
  },
];
const BAND_CHART_OPTIONS: readonly SegmentedOption<PracticeOptions["bandChart"]>[] = [
  { value: "bars", label: "By exercise", icon: Rows3, title: "One bar per exercise" },
  { value: "donut", label: "Overall", icon: ChartPie, title: "Every score in one donut" },
];
const ACTIVITY_CHART_OPTIONS: readonly SegmentedOption<PracticeOptions["activityChart"]>[] = [
  {
    value: "count",
    label: "Scores recorded",
    icon: ChartColumn,
    title: "How many scores were recorded",
  },
  {
    value: "average",
    label: "Average score",
    icon: ChartLine,
    title: "How good the scores were",
  },
];
const DISTRIBUTION_OPTIONS: readonly SegmentedOption<PracticeOptions["distribution"]>[] = [
  { value: "bands", label: "10-point ranges", icon: ChartColumn, title: "Best scores per ten points" },
  { value: "stars", label: "Star ratings", icon: Award, title: "Best scores per star rating" },
];

/** A chart's key facts, for screen readers; the cards render it where sighted readers see the chart. */
function figures(parts: string[]): string {
  return parts.join(". ") + ".";
}

/** What the coloured marks of a chart stand for. */
function Legend({
  items,
  className,
}: {
  items: { color: string; label: string; detail?: string }[];
  className?: string;
}) {
  return (
    <ul
      className={cn(
        "flex flex-wrap items-center justify-center gap-x-4 gap-y-1.5 text-xs",
        className
      )}
    >
      {items.map((item) => (
        <li key={item.label} className="flex items-center gap-1.5">
          <span
            className="size-2.5 shrink-0 rounded-sm"
            style={{ backgroundColor: item.color }}
            aria-hidden
          />
          <span className="text-muted-foreground">{item.label}</span>
          {item.detail !== undefined && (
            <span className="font-semibold tabular-nums">{item.detail}</span>
          )}
        </li>
      ))}
    </ul>
  );
}

/* Key numbers --------------------------------------------------------------- */

const TINTS = {
  indigo: { tile: "bg-indigo-600", wash: "from-indigo-500/15" },
  sky: { tile: "bg-sky-600", wash: "from-sky-500/15" },
  violet: { tile: "bg-violet-600", wash: "from-violet-500/15" },
  amber: { tile: "bg-amber-500", wash: "from-amber-500/15" },
  orange: { tile: "bg-orange-500", wash: "from-orange-500/15" },
  rose: { tile: "bg-rose-500", wash: "from-rose-500/15" },
} as const;

/** A bar split into coloured shares. */
function ShareBar({ segments }: { segments: { value: number; color: string }[] }) {
  const total = segments.reduce((sum, segment) => sum + segment.value, 0);
  return (
    <div className="flex h-1.5 overflow-hidden rounded-full bg-muted" aria-hidden>
      {total > 0 &&
        segments.map((segment, index) =>
          segment.value > 0 ? (
            <span
              key={index}
              className="h-full transition-[width] duration-500"
              style={{
                width: `${(segment.value / total) * 100}%`,
                backgroundColor: segment.color,
              }}
            />
          ) : null
        )}
    </div>
  );
}

function KpiCard({
  icon: Icon,
  tint,
  label,
  value,
  caption,
  meter,
}: {
  icon: typeof Users;
  tint: keyof typeof TINTS;
  label: string;
  value: string | number;
  caption: string;
  meter?: ReactNode;
}) {
  return (
    <Card className="relative overflow-hidden">
      <div
        aria-hidden
        className={cn(
          "pointer-events-none absolute inset-0 bg-gradient-to-br via-transparent to-transparent",
          TINTS[tint].wash
        )}
      />
      <CardContent className="relative space-y-3">
        <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:gap-2.5">
          <span
            className={cn(
              "flex size-9 shrink-0 items-center justify-center rounded-xl text-white shadow-sm",
              TINTS[tint].tile
            )}
          >
            <Icon className="size-4.5" aria-hidden />
          </span>
          <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">
            {label}
          </p>
        </div>
        <div>
          <p className="font-heading text-3xl leading-none font-semibold tabular-nums">{value}</p>
          {/* Two lines' room, so the share bars of a row of cards line up. */}
          <p className="mt-2 min-h-8 text-xs leading-snug text-muted-foreground">{caption}</p>
        </div>
        {meter}
      </CardContent>
    </Card>
  );
}

/** The headline numbers, each on a card, with a share bar where one says more than the number. */
function Kpis({ summary, bands }: { summary: PracticeSummary; bands: BandShare[] }) {
  const withWorksheet = summary.students + summary.notStarted;
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
      <KpiCard
        icon={Users}
        tint="indigo"
        label="Students"
        value={summary.students}
        caption={
          summary.notStarted > 0
            ? `${summary.notStarted} more have a worksheet but no score`
            : withWorksheet > 0
              ? "Everyone with a worksheet has played"
              : "No one has finished a game yet"
        }
        meter={
          <ShareBar
            segments={[
              { value: summary.students, color: "#6366f1" },
              { value: summary.notStarted, color: "#c7d2fe" },
            ]}
          />
        }
      />
      <KpiCard
        icon={Target}
        tint="sky"
        label="Best scores"
        value={summary.scores}
        caption={`across ${summary.worksheets} ${summary.worksheets === 1 ? "worksheet" : "worksheets"}`}
      />
      <KpiCard
        icon={Gauge}
        tint="violet"
        label="Average score"
        value={summary.average === null ? "—" : `${summary.average}%`}
        caption="of every best score"
        meter={
          <ShareBar
            segments={bands.map((share) => ({
              value: share.count,
              color: BAND_COLOR[share.band],
            }))}
          />
        }
      />
      <KpiCard
        icon={Award}
        tint="amber"
        label="Excellent rate"
        value={summary.excellentRate === null ? "—" : `${summary.excellentRate}%`}
        caption={`${summary.excellent} ${summary.excellent === 1 ? "score" : "scores"} of 90% or more`}
        meter={
          <ShareBar
            segments={[
              { value: summary.excellentRate ?? 0, color: "#f59e0b" },
              { value: 100 - (summary.excellentRate ?? 0), color: "#fde68a" },
            ]}
          />
        }
      />
      <KpiCard
        icon={Zap}
        tint="orange"
        label="XP earned"
        value={summary.xp.toLocaleString("en-HK")}
        caption={
          summary.students > 0
            ? `by ${summary.students} ${summary.students === 1 ? "student" : "students"} online`
            : "none yet"
        }
      />
      <KpiCard
        icon={Pause}
        tint="rose"
        label="In progress"
        value={summary.inProgress}
        caption={
          summary.inProgress > 0 ? "exercises left part-way" : "no exercise left part-way"
        }
      />
    </div>
  );
}

/* Average score by exercise -------------------------------------------------- */

/** Where each ring sits, from the outside in; the hole in the middle holds the overall average. */
const RING_RADII = [
  { innerRadius: "80%", outerRadius: "94%" },
  { innerRadius: "60%", outerRadius: "74%" },
  { innerRadius: "40%", outerRadius: "54%" },
];

interface RingDatum {
  exercise: WorksheetExercise;
  name: string;
  average: number | null;
  count: number;
  /** `score`: the filled part of the ring; `track`: the rest; `none`: no score to fill it with. */
  kind: "score" | "track" | "none";
  value: number;
  fill: string;
}

function ringData(item: ExerciseAverage): RingDatum[] {
  const base = {
    exercise: item.exercise,
    name: EXERCISE_LABELS[item.exercise],
    average: item.average,
    count: item.count,
  };
  const value = item.average ?? 0;
  if (value === 0) return [{ ...base, kind: "none", value: 100, fill: TRACK }];
  const score: RingDatum = {
    ...base,
    kind: "score",
    value,
    fill: EXERCISE_COLOR[item.exercise],
  };
  return value >= 100
    ? [score]
    : [score, { ...base, kind: "track", value: 100 - value, fill: TRACK }];
}

function RingTooltip({ active, payload }: TooltipContentProps) {
  const datum = tooltipData<RingDatum>(payload[0]);
  if (!active || !datum.exercise) return null;
  return (
    <TooltipFrame
      title={datum.name}
      rows={[
        {
          color: EXERCISE_COLOR[datum.exercise],
          name: "Average best score",
          value: datum.average === null ? "Not played yet" : `${datum.average}%`,
        },
        { name: "Scores", value: String(datum.count) },
      ]}
    />
  );
}

/** One ring per exercise, filled to its mean best score; the legend drops below it in a narrow card. */
function Rings({ averages, overall }: { averages: ExerciseAverage[]; overall: number | null }) {
  return (
    <div className="flex flex-col items-center gap-5 @md:flex-row @md:justify-center @md:gap-8">
      <div className="relative h-60 w-60 shrink-0">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Tooltip content={(props) => <RingTooltip {...props} />} />
            {averages.map((item, index) => (
              <Pie
                key={item.exercise}
                data={ringData(item)}
                dataKey="value"
                nameKey="name"
                startAngle={90}
                endAngle={-270}
                innerRadius={RING_RADII[index].innerRadius}
                outerRadius={RING_RADII[index].outerRadius}
                paddingAngle={item.average === null ? 0 : 2}
                cornerRadius={8}
                stroke="none"
                animationDuration={700}
              />
            ))}
          </PieChart>
        </ResponsiveContainer>
        <div
          className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center"
          aria-hidden
        >
          <p className="font-heading text-3xl leading-none font-semibold tabular-nums">
            {overall === null ? "—" : `${overall}%`}
          </p>
          <p className="mt-1 text-xs text-muted-foreground">overall</p>
        </div>
      </div>
      <ul className="w-full space-y-3 @md:w-auto @md:min-w-52">
        {averages.map((item) => (
          <li key={item.exercise} className="flex items-center gap-3">
            <span
              className="size-2.5 shrink-0 rounded-full"
              style={{ backgroundColor: EXERCISE_COLOR[item.exercise] }}
              aria-hidden
            />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">
                {EXERCISE_LABELS[item.exercise]}
              </span>
              <span className="block text-xs text-muted-foreground">
                {item.count === 0
                  ? "not played yet"
                  : `${item.count} ${item.count === 1 ? "score" : "scores"}`}
              </span>
            </span>
            <span className="font-heading text-lg font-semibold tabular-nums">
              {item.average === null ? "—" : `${item.average}%`}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function VersionBarsTooltip({
  active,
  payload,
  label,
  levels,
}: TooltipContentProps & { levels: ContentLevel[] }) {
  if (!active || !payload.length) return null;
  return (
    <TooltipFrame
      title={String(label)}
      rows={levels.map((level) => {
        const entry = payload.find((item) => item.dataKey === level);
        return {
          color: LEVEL_COLOR[level],
          name: LEVEL_LABEL[level],
          value: entry?.value == null ? "Not played" : `${entry.value}%`,
        };
      })}
    />
  );
}

/** A bar per session version beside each exercise. */
function VersionBars({ data }: { data: ExerciseByLevel[] }) {
  const levels = REPORT_LEVELS.filter((level) => data.some((datum) => datum[level] !== null));
  const chartData = data.map((datum) => ({ ...datum, label: EXERCISE_LABELS[datum.exercise] }));
  return (
    <div className="space-y-2">
      <ResponsiveContainer width="100%" height={228}>
        <BarChart
          data={chartData}
          margin={{ top: 8, right: 8, left: -4, bottom: 0 }}
          barCategoryGap="28%"
          barGap={4}
        >
          <CartesianGrid {...GRID} />
          <XAxis dataKey="label" {...AXIS} tickMargin={10} interval={0} />
          <YAxis domain={[0, 100]} {...AXIS} width={40} tickFormatter={asPercent} />
          <Tooltip
            cursor={CURSOR}
            content={(props) => <VersionBarsTooltip {...props} levels={levels} />}
          />
          {levels.map((level) => (
            <Bar
              key={level}
              dataKey={level}
              name={LEVEL_LABEL[level]}
              fill={LEVEL_COLOR[level]}
              radius={[5, 5, 0, 0]}
              maxBarSize={34}
              animationDuration={500}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
      <Legend items={levels.map((level) => ({ color: LEVEL_COLOR[level], label: LEVEL_LABEL[level] }))} />
    </div>
  );
}

/* Result bands --------------------------------------------------------------- */

type BandDatum = { exercise: WorksheetExercise; label: string; total: number } & Record<
  Band,
  number
>;

function BandBarsTooltip({ active, payload, label }: TooltipContentProps) {
  if (!active || !payload.length) return null;
  const rows = tooltipEntries(payload).map((entry) => {
    const band = BANDS.find((item) => item.id === entry.dataKey);
    return {
      color: band ? BAND_COLOR[band.id] : undefined,
      name: band?.label ?? String(entry.name),
      value: `${entry.value ?? 0}%`,
    };
  });
  const total = tooltipData<{ total?: number }>(payload[0]).total ?? 0;
  return <TooltipFrame title={`${label} · ${total} ${total === 1 ? "score" : "scores"}`} rows={rows} />;
}

/** One bar per exercise, split into the four bands. */
function BandBars({ rows }: { rows: ScoreRow[] }) {
  const { byExercise } = useMemo(() => bandBreakdown(rows), [rows]);
  const data: BandDatum[] = byExercise.map((item) => {
    const datum = {
      exercise: item.exercise,
      label: EXERCISE_LABELS[item.exercise],
      total: item.total,
    } as BandDatum;
    for (const share of item.bands) datum[share.band] = share.percent;
    return datum;
  });
  return (
    <div className="space-y-2">
      <ResponsiveContainer width="100%" height={204}>
        <BarChart
          data={data}
          layout="vertical"
          margin={{ top: 4, right: 8, left: 4, bottom: 4 }}
          barCategoryGap="36%"
        >
          <XAxis type="number" domain={[0, 100]} hide />
          <YAxis
            type="category"
            dataKey="label"
            width={112}
            axisLine={false}
            tickLine={false}
            tick={{ fill: "var(--foreground)", fontSize: 12, fontWeight: 500 }}
          />
          <Tooltip cursor={CURSOR} content={(props) => <BandBarsTooltip {...props} />} />
          <BarStack radius={5}>
            {BANDS.map((band) => (
              <Bar
                key={band.id}
                dataKey={band.id}
                name={band.label}
                fill={BAND_COLOR[band.id]}
                barSize={18}
                animationDuration={500}
              />
            ))}
          </BarStack>
        </BarChart>
      </ResponsiveContainer>
      <Legend
        items={BANDS.map((band) => ({
          color: BAND_COLOR[band.id],
          label: `${band.label} · ${band.range}`,
        }))}
      />
    </div>
  );
}

const bandLabel = (band: Band): string => BANDS.find((item) => item.id === band)?.label ?? band;
const bandRange = (band: Band): string => BANDS.find((item) => item.id === band)?.range ?? "";

function BandDonutTooltip({ active, payload }: TooltipContentProps) {
  const datum = tooltipData<BandShare>(payload[0]);
  if (!active || !datum.band) return null;
  return (
    <TooltipFrame
      title={bandLabel(datum.band)}
      rows={[{ color: BAND_COLOR[datum.band], name: "Scores", value: String(datum.count) }]}
    />
  );
}

/** Every score at once, split into the four bands. */
function BandDonut({ overall }: { overall: BandShare[] }) {
  const slices = overall.map((share) => ({
    ...share,
    label: bandLabel(share.band),
    fill: BAND_COLOR[share.band],
  }));
  const total = overall.reduce((sum, share) => sum + share.count, 0);
  return (
    <div className="flex flex-col items-center gap-5 @md:flex-row @md:justify-center @md:gap-8">
      <div className="relative h-52 w-52 shrink-0">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Tooltip content={(props) => <BandDonutTooltip {...props} />} />
            <Pie
              data={slices}
              dataKey="count"
              nameKey="label"
              innerRadius="64%"
              outerRadius="92%"
              paddingAngle={2}
              cornerRadius={6}
              stroke="none"
              animationDuration={500}
            />
          </PieChart>
        </ResponsiveContainer>
        <div
          className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center"
          aria-hidden
        >
          <p className="font-heading text-3xl leading-none font-semibold tabular-nums">{total}</p>
          <p className="mt-1 text-xs text-muted-foreground">{total === 1 ? "score" : "scores"}</p>
        </div>
      </div>
      <ul className="w-full space-y-3 @md:w-auto @md:min-w-52">
        {slices.map((slice) => (
          <li key={slice.band} className="flex items-center gap-3">
            <span
              className="size-2.5 shrink-0 rounded-sm"
              style={{ backgroundColor: slice.fill }}
              aria-hidden
            />
            <span className="min-w-0 flex-1">
              <span className="block truncate text-sm font-medium">{slice.label}</span>
              <span className="block text-xs text-muted-foreground">{bandRange(slice.band)}</span>
            </span>
            <span className="font-heading text-lg font-semibold tabular-nums">{slice.percent}%</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/* Score distribution --------------------------------------------------------- */

function DistributionTooltip({
  active,
  payload,
  label,
  total,
}: TooltipContentProps & { total: number }) {
  const entry = payload[0];
  if (!active || !entry) return null;
  const count = Number(entry.value ?? 0);
  return (
    <TooltipFrame
      title={`${label}${String(label).includes("★") ? "" : "%"}`}
      rows={[
        {
          color: BAND_COLOR[tooltipData<{ band: Band }>(entry).band],
          name: "Scores",
          value: String(count),
        },
        { name: "Share", value: total === 0 ? "0%" : `${Math.round((count / total) * 100)}%` },
      ]}
    />
  );
}

/** How many best scores fall in each ten-point range, or in each star rating. */
function Distribution({
  data,
  total,
}: {
  data: (DistributionBar & { fill: string })[];
  total: number;
}) {
  return (
    <div className="space-y-2">
      <ResponsiveContainer width="100%" height={228}>
        <BarChart data={data} margin={{ top: 8, right: 8, left: -8, bottom: 0 }} barCategoryGap="22%">
          <CartesianGrid {...GRID} />
          {/* With eleven ranges, a narrow chart leaves out the labels that would overlap. */}
          <XAxis
            dataKey="label"
            {...AXIS}
            tickMargin={10}
            minTickGap={14}
            interval="preserveStartEnd"
          />
          <YAxis {...AXIS} width={32} allowDecimals={false} />
          <Tooltip
            cursor={CURSOR}
            content={(props) => <DistributionTooltip {...props} total={total} />}
          />
          {/* Each bar takes its colour from its data entry. */}
          <Bar dataKey="count" radius={[5, 5, 0, 0]} maxBarSize={44} animationDuration={500} />
        </BarChart>
      </ResponsiveContainer>
      <Legend
        items={BANDS.map((band) => ({
          color: BAND_COLOR[band.id],
          label: `${band.label} · ${band.range}`,
        }))}
      />
    </div>
  );
}

/* Activity ------------------------------------------------------------------- */

function ActivityTooltip({
  active,
  payload,
  byExercise,
}: TooltipContentProps & { byExercise: boolean }) {
  const first = payload[0];
  if (!active || !first) return null;
  const datum = tooltipData<{ title?: string }>(first);
  const rows = byExercise
    ? tooltipEntries(payload).map((entry) => ({
        color: EXERCISE_COLOR[entry.dataKey as WorksheetExercise],
        name: EXERCISE_LABELS[entry.dataKey as WorksheetExercise],
        value: String(entry.value ?? 0),
      }))
    : [{ color: "#8b5cf6", name: "Average score", value: asPercent(first.value) }];
  return <TooltipFrame title={datum.title ?? ""} rows={rows} />;
}

/** Scores over time: how many were recorded, or how good they were. */
function ActivityChart({
  rows,
  overall,
  mode,
  onMode,
  className,
}: {
  rows: ScoreRow[];
  /** The mean of every score in view, drawn as the line each period is compared with. */
  overall: number | null;
  mode: PracticeOptions["activityChart"];
  onMode: (mode: PracticeOptions["activityChart"]) => void;
  className?: string;
}) {
  // Day by day reads best for a few weeks; longer stretches go by week or month.
  const span = useMemo(() => spanDays(rows), [rows]);
  const available = useMemo(() => granularitiesFor(span), [span]);
  const [chosen, setChosen] = useState<Granularity | null>(null);
  const granularity =
    chosen && available.includes(chosen) ? chosen : defaultGranularity(span);
  const points = useMemo(() => activitySeries(rows, granularity), [rows, granularity]);
  const gradientId = `activity-${useId().replace(/[^a-zA-Z0-9]/g, "")}`;
  const margin = { top: 8, right: 12, left: -8, bottom: 0 };
  const labelFigures = points
    .filter((point) => point.count > 0)
    .map((point) => `${point.title}: ${point.count} scores`);

  return (
    <ChartCard
      className={className}
      title="Activity"
      description={
        mode === "count"
          ? "Best scores recorded over time"
          : "How good the recorded scores were over time"
      }
      summary={figures(labelFigures.length > 0 ? labelFigures : ["No scores"])}
      empty={points.length === 0 && "No scores for these filters."}
      action={
        <Segmented
          label="What the activity chart shows"
          value={mode}
          onChange={onMode}
          collapseTo={LABELS_FROM}
          options={ACTIVITY_CHART_OPTIONS}
        />
      }
    >
      {mode === "count" ? (
        <ResponsiveContainer width="100%" height={228}>
          <BarChart data={points} margin={margin} barCategoryGap="22%">
            <CartesianGrid {...GRID} />
            <XAxis
              dataKey="label"
              {...AXIS}
              tickMargin={10}
              minTickGap={28}
              interval="preserveStartEnd"
            />
            <YAxis {...AXIS} width={32} allowDecimals={false} />
            <Tooltip
              cursor={CURSOR}
              content={(props) => <ActivityTooltip {...props} byExercise />}
            />
            <BarStack radius={4}>
              {REPORT_EXERCISES.map((exercise) => (
                <Bar
                  key={exercise}
                  dataKey={exercise}
                  name={EXERCISE_LABELS[exercise]}
                  fill={EXERCISE_COLOR[exercise]}
                  animationDuration={500}
                />
              ))}
            </BarStack>
          </BarChart>
        </ResponsiveContainer>
      ) : (
        <ResponsiveContainer width="100%" height={228}>
          <AreaChart data={points} margin={margin}>
            <defs>
              <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#8b5cf6" stopOpacity={0.35} />
                <stop offset="100%" stopColor="#8b5cf6" stopOpacity={0.02} />
              </linearGradient>
            </defs>
            <CartesianGrid {...GRID} />
            <XAxis
              dataKey="label"
              {...AXIS}
              tickMargin={10}
              minTickGap={28}
              interval="preserveStartEnd"
            />
            <YAxis domain={[0, 100]} {...AXIS} width={40} tickFormatter={asPercent} />
            <Tooltip content={(props) => <ActivityTooltip {...props} byExercise={false} />} />
            {overall !== null && (
              <ReferenceLine
                y={overall}
                stroke="var(--muted-foreground)"
                strokeDasharray="4 4"
                label={{
                  value: `Overall ${overall}%`,
                  position: "insideTopRight",
                  fill: "var(--muted-foreground)",
                  fontSize: 11,
                }}
              />
            )}
            <Area
              type="monotone"
              dataKey="average"
              stroke="#8b5cf6"
              strokeWidth={2.5}
              fill={`url(#${gradientId})`}
              connectNulls
              dot={false}
              activeDot={{ r: 5, strokeWidth: 0 }}
              animationDuration={600}
            />
          </AreaChart>
        </ResponsiveContainer>
      )}
      {points.length > 0 && (
        <div className="flex flex-wrap items-center justify-between gap-x-4 gap-y-2 pt-2">
          <Legend
            className="justify-start"
            items={
              mode === "count"
                ? REPORT_EXERCISES.map((exercise) => ({
                    color: EXERCISE_COLOR[exercise],
                    label: EXERCISE_LABELS[exercise],
                  }))
                : [
                    { color: "#8b5cf6", label: "Average score" },
                    {
                      color: "var(--muted-foreground)",
                      label: "Overall",
                      detail: overall === null ? undefined : `${overall}%`,
                    },
                  ]
            }
          />
          <Segmented
            label="Group the activity by"
            value={granularity}
            onChange={setChosen}
            options={GRANULARITIES.map((option) => ({
              ...option,
              // A span too long for a granularity would be unreadable, so it is not offered.
              title: available.includes(option.value)
                ? undefined
                : `Too long a period to group by ${option.label.toLowerCase()}`,
              disabled: !available.includes(option.value),
            }))}
          />
        </div>
      )}
    </ChartCard>
  );
}

/* Top students --------------------------------------------------------------- */

function TopStudents({
  students,
  onSeeStudents,
}: {
  students: StudentStats[];
  onSeeStudents: () => void;
}) {
  const top = students.filter((student) => student.average !== null).slice(0, 5);
  return (
    <Card>
      <CardHeader>
        <CardTitle>Top students</CardTitle>
        <CardDescription className="text-xs">
          Highest average of their best scores
        </CardDescription>
        <CardAction>
          <Button variant="ghost" size="sm" onClick={onSeeStudents} className="gap-1">
            All students
            <ArrowRight className="size-3.5" aria-hidden />
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent>
        {top.length === 0 ? (
          <p className="py-6 text-center text-sm text-muted-foreground">
            No scores for these filters.
          </p>
        ) : (
          <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-5">
            {top.map((student, index) => (
              <li
                key={student.userId}
                className={cn(
                  "rounded-xl p-3",
                  // The same soft backgrounds as the games, lightest for the leader.
                  index === 0
                    ? "bg-amber-50 ring-1 ring-amber-200 dark:bg-amber-950/40 dark:ring-amber-900"
                    : "bg-muted/50"
                )}
              >
                <div className="flex items-center gap-2">
                  <RankBadge rank={index + 1} />
                  <StudentAvatar
                    name={student.userName}
                    email={student.email}
                    seed={student.userId}
                  />
                  <span className="min-w-0">
                    <span className="block truncate text-sm font-semibold">
                      {student.userName || student.email || "Unknown"}
                    </span>
                    <span className="block truncate text-xs text-muted-foreground">
                      {student.scores} {student.scores === 1 ? "score" : "scores"} ·{" "}
                      {student.xp.toLocaleString("en-HK")} XP
                    </span>
                  </span>
                </div>
                <div className="mt-3 flex items-center justify-between">
                  <span className="font-heading text-2xl font-semibold tabular-nums">
                    {student.average}%
                  </span>
                  <Stars count={starsFor(student.average!)} size="size-4" />
                </div>
              </li>
            ))}
          </ol>
        )}
      </CardContent>
    </Card>
  );
}

/* The view ------------------------------------------------------------------ */

interface PracticeOverviewProps {
  /** The worksheets the filters select. */
  worksheets: PracticeReportWorksheet[];
  /** The best scores the filters select. */
  rows: ScoreRow[];
  /** The students behind those scores, best first by the ranking in use. */
  students: StudentStats[];
  options: PracticeOptions;
  onOptions: (patch: Partial<PracticeOptions>) => void;
  onSeeStudents: () => void;
}

export function PracticeOverview({
  worksheets,
  rows,
  students,
  options,
  onOptions,
  onSeeStudents,
}: PracticeOverviewProps) {
  const summary = useMemo(() => summarize(worksheets, rows), [worksheets, rows]);
  const bands = useMemo(() => bandBreakdown(rows), [rows]);
  const averages = useMemo(() => averageByExercise(rows), [rows]);
  const byLevel = useMemo(() => averageByLevel(rows), [rows]);
  const distribution = useMemo(
    () =>
      scoreDistribution(rows, options.distribution).map((bar) => ({
        ...bar,
        fill: BAND_COLOR[bar.band],
      })),
    [rows, options.distribution]
  );
  const noScores = rows.length === 0;
  const exerciseFigures = averages.map((item) =>
    item.average === null
      ? `${EXERCISE_LABELS[item.exercise]}: not played`
      : `${EXERCISE_LABELS[item.exercise]}: ${item.average}% on average from ${item.count} scores`
  );
  const bandFigures = bands.byExercise.map(
    (item) =>
      `${EXERCISE_LABELS[item.exercise]}: ${item.bands
        .filter((share) => share.count > 0)
        .map((share) => `${share.count} ${bandLabel(share.band)}`)
        .join(", ")}`
  );

  return (
    <div className="space-y-4">
      <Kpis summary={summary} bands={bands.overall} />

      <div className="grid gap-4 lg:grid-cols-12">
        <ChartCard
          className="lg:col-span-5"
          title="Average score by exercise"
          description="Mean of every student's best result"
          summary={figures(exerciseFigures)}
          empty={noScores && "No scores for these filters."}
          action={
            <Segmented
              label="How to draw the average by exercise"
              value={options.exerciseChart}
              onChange={(exerciseChart) => onOptions({ exerciseChart })}
              collapseTo={LABELS_FROM}
              options={EXERCISE_CHART_OPTIONS}
            />
          }
        >
          {options.exerciseChart === "rings" ? (
            <Rings averages={averages} overall={summary.average} />
          ) : (
            <VersionBars data={byLevel} />
          )}
        </ChartCard>

        <ChartCard
          className="lg:col-span-7"
          title="How students are doing"
          description="Best scores by result band"
          summary={figures(bandFigures)}
          empty={noScores && "No scores for these filters."}
          action={
            <Segmented
              label="How to draw the result bands"
              value={options.bandChart}
              onChange={(bandChart) => onOptions({ bandChart })}
              collapseTo={LABELS_FROM}
              options={BAND_CHART_OPTIONS}
            />
          }
        >
          {options.bandChart === "bars" ? (
            <BandBars rows={rows} />
          ) : (
            <BandDonut overall={bands.overall} />
          )}
        </ChartCard>

        <ChartCard
          className="lg:col-span-7"
          title="Score distribution"
          description={
            options.distribution === "bands"
              ? "Best scores per ten-point range"
              : "Best scores per star rating"
          }
          summary={figures(distribution.map((bar) => `${bar.label}: ${bar.count} scores`))}
          empty={noScores && "No scores for these filters."}
          action={
            <Segmented
              label="How to group the score distribution"
              value={options.distribution}
              onChange={(distribution) => onOptions({ distribution })}
              collapseTo={LABELS_FROM}
              options={DISTRIBUTION_OPTIONS}
            />
          }
        >
          <Distribution data={distribution} total={rows.length} />
        </ChartCard>

        <ActivityChart
          className="lg:col-span-5"
          rows={rows}
          overall={summary.average}
          mode={options.activityChart}
          onMode={(activityChart) => onOptions({ activityChart })}
        />
      </div>

      <TopStudents students={students} onSeeStudents={onSeeStudents} />
    </div>
  );
}
