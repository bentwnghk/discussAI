"use client";

import { useCallback, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import {
  CalendarRange,
  Download,
  Gamepad2,
  LayoutDashboard,
  ListChecks,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Users,
  X,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Sheet, SheetContent, SheetDescription, SheetHeader, SheetTitle } from "@/components/ui/sheet";
import { Switch } from "@/components/ui/switch";
import { PracticeOverview } from "@/components/admin/practice-overview";
import { ScoresTable, StudentsTable } from "@/components/admin/practice-tables";
import { SessionDrawer, StudentDrawer } from "@/components/admin/practice-drawers";
import {
  EmptyNote,
  EXERCISE_COLOR,
  FilterChip,
  LEVEL_COLOR,
  LEVEL_LABEL,
  PracticeSkeleton,
  Segmented,
  type SegmentedOption,
} from "@/components/admin/practice-ui";
import {
  SCORE_COLUMNS,
  STUDENT_COLUMNS,
  usePracticeOptions,
  type PracticeOptions,
} from "@/components/admin/practice-options";
import { csvFilename, downloadCsv, scoresCsv, studentsCsv } from "@/components/admin/practice-export";
import { EXERCISE_LABELS } from "@/lib/worksheet/practice";
import { REPORT_EXERCISES, REPORT_LEVELS } from "@/lib/worksheet/report";
import {
  DEFAULT_FILTERS,
  RANGE_OPTIONS,
  activeFilterCount,
  filterWorksheets,
  filterWorksheetsByOwner,
  formatHktTime,
  hktDay,
  lastActivity,
  rangeLabel,
  rankStudents,
  scoreRows,
  scoreRowsIn,
  shiftDay,
  sortScores,
  sortStudents,
  toggleSelection,
  type PracticeFilters,
  type RangePreset,
  type RankMetric,
  type ScoreSortKey,
  type SortState,
  type StudentSortKey,
} from "@/lib/worksheet/report-stats";
import { cn } from "@/lib/utils";
import type { PracticeReport, PracticeReportWorksheet } from "@/types";

type View = "overview" | "students" | "scores";

const VIEWS: readonly SegmentedOption<View>[] = [
  { value: "overview", label: "Overview", icon: LayoutDashboard },
  { value: "students", label: "Students", icon: Users },
  { value: "scores", label: "Scores", icon: ListChecks },
];

const RANK_BY: readonly SegmentedOption<RankMetric>[] = [
  { value: "average", label: "By average" },
  { value: "xp", label: "By XP" },
  { value: "scores", label: "By scores" },
];

const DENSITIES: readonly SegmentedOption<PracticeOptions["density"]>[] = [
  { value: "comfortable", label: "Comfortable" },
  { value: "compact", label: "Compact" },
];

const NO_WORKSHEETS: PracticeReportWorksheet[] = [];

/** `3 students`, `1 student`: a number with a noun that takes an s. */
function count(total: number, noun: string): string {
  return `${total.toLocaleString("en-HK")} ${noun}${total === 1 ? "" : "s"}`;
}

const isMetric = (key: string): key is RankMetric =>
  key === "average" || key === "xp" || key === "scores";

/**
 * A side panel: what it shows stays in place until it has finished closing,
 * so the exit animation has something to draw.
 */
function usePanel() {
  const [id, setId] = useState<string | null>(null);
  const [open, setOpen] = useState(false);
  // The item being closed, so one opened meanwhile is not thrown away with it.
  const closing = useRef<string | null>(null);

  const show = useCallback((next: string) => {
    closing.current = null;
    setId(next);
    setOpen(true);
  }, []);
  const hide = useCallback((which: string) => {
    closing.current = which;
    setOpen(false);
  }, []);
  const forget = useCallback(() => {
    const which = closing.current;
    closing.current = null;
    setId((current) => (current === which ? null : current));
  }, []);

  return { id, open, show, hide, forget };
}

/** A column's id in the list's order, added or removed. */
function withColumn<K extends string>(shown: readonly K[], all: readonly K[], id: K): K[] {
  const next = new Set(shown);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return all.filter((column) => next.has(column));
}

/** The columns of one table, each switched on or off. */
function ColumnList<K extends string>({
  table,
  columns,
  shown,
  onToggle,
}: {
  /** The table's name, so each switch says what it switches. */
  table: string;
  columns: readonly { id: K; label: string; required?: boolean }[];
  shown: readonly K[];
  onToggle: (next: K[]) => void;
}) {
  const all = columns.map((column) => column.id);
  return (
    <section>
      <h3 className="text-sm font-semibold">{table}</h3>
      <ul className="mt-2 space-y-0.5">
        {columns.map((column) => (
          <li key={column.id}>
            <Label
              className={cn(
                "w-full rounded-lg px-2 py-1.5 font-normal",
                column.required ? "opacity-60" : "hover:bg-muted"
              )}
            >
              <span className="flex-1">
                {column.label}
                {/* The switch is named by this label, so it says which table it is in. */}
                <span className="sr-only"> in the {table}</span>
              </span>
              {column.required ? (
                <span className="text-xs text-muted-foreground">Always shown</span>
              ) : (
                <Switch
                  size="sm"
                  checked={shown.includes(column.id)}
                  onCheckedChange={() => onToggle(withColumn(shown, all, column.id))}
                />
              )}
            </Label>
          </li>
        ))}
      </ul>
    </section>
  );
}

interface PracticeReportProps {
  report: PracticeReport | null;
  /** A fetch is in flight. */
  loading: boolean;
  error: string | null;
  /** When what is on screen was fetched. */
  updatedAt: number | null;
  /** Fetches the report again. */
  onRetry: () => void;
  /** Opens the discussion behind a session, as the Usage tab does. */
  onOpenSession: (sessionId: string) => void;
  /**
   * False for a teacher: the tutor-credit figures are not in their data, so
   * the column and the drawer line are hidden rather than showing zeros.
   */
  canSeeCosts?: boolean;
}

/** The Practice tab: every in-scope student's online practice scores, filtered, charted and drilled into. */
export default function PracticeReport({
  report,
  loading,
  error,
  updatedAt,
  onRetry,
  onOpenSession,
  canSeeCosts = true,
}: PracticeReportProps) {
  const [view, setView] = useState<View>("overview");
  const [filters, setFilters] = useState<PracticeFilters>(DEFAULT_FILTERS);
  const [options, updateOptions, resetOptions] = usePracticeOptions();
  const [customiseOpen, setCustomiseOpen] = useState(false);
  const [studentSort, setStudentSort] = useState<SortState<StudentSortKey>>({
    key: "average",
    desc: true,
  });
  const [scoreSort, setScoreSort] = useState<SortState<ScoreSortKey>>({
    key: "playedAt",
    desc: true,
  });
  const studentPanel = usePanel();
  const sessionPanel = usePanel();

  // "Today" is the day of the data on screen, so the report does not shift under the admin between refreshes.
  const [mountedAt] = useState(() => Date.now());
  const now = updatedAt ?? mountedAt;

  const all = report?.worksheets ?? NO_WORKSHEETS;
  const users = useMemo(() => report?.users ?? [], [report]);
  const narrowing = activeFilterCount(filters) > 0;

  /** The classes in scope, for the class filter. */
  const classOptions = useMemo(() => {
    const byId = new Map<string, string>();
    for (const user of users) {
      for (const c of user.classes) {
        if (!byId.has(c.id)) byId.set(c.id, c.name);
      }
    }
    return [...byId.entries()].map(([id, name]) => ({ id, name }));
  }, [users]);

  /* The data, filtered once for every view ---------------------------------- */

  // Who owns what narrows first (class, audience), then the worksheet's own
  // filters (search, version, exercises, period).
  const ownerNarrowed = useMemo(
    () => filterWorksheetsByOwner(all, filters, users),
    [all, filters, users]
  );
  const worksheets = useMemo(
    () => filterWorksheets(ownerNarrowed, filters),
    [ownerNarrowed, filters]
  );
  const rows = useMemo(
    () => scoreRowsIn(ownerNarrowed, filters, now),
    [ownerNarrowed, filters, now]
  );
  // By the ranking of the moment, which the Overview's top list and the drawer look things up in.
  const rankedBy = isMetric(studentSort.key) ? studentSort.key : "average";
  const ranked = useMemo(() => rankStudents(rows, worksheets, rankedBy), [rows, worksheets, rankedBy]);
  const sortedStudents = useMemo(() => sortStudents(ranked, studentSort), [ranked, studentSort]);
  const sortedRows = useMemo(() => sortScores(rows, scoreSort), [rows, scoreSort]);

  /** The first and last day with a score, to bound the custom period. */
  const bounds = useMemo(() => {
    const days = scoreRows(all)
      .map((row) => row.day)
      .filter((day) => day !== "")
      .sort();
    return days.length === 0 ? null : { min: days[0], max: days[days.length - 1] };
  }, [all]);

  /** What the filters leave in, for the drawers' captions. */
  const scope = useMemo(() => {
    const parts: string[] = [];
    const period = rangeLabel(filters);
    if (period) parts.push(period);
    if (filters.classId) {
      parts.push(`class ${classOptions.find((c) => c.id === filters.classId)?.name ?? ""}`.trimEnd());
    }
    if (filters.audience !== "all") {
      parts.push(filters.audience === "students" ? "students" : "teachers");
    }
    if (filters.levels.length > 0) {
      parts.push(filters.levels.map((level) => LEVEL_LABEL[level]).join(" and "));
    }
    if (filters.exercises.length > 0) {
      parts.push(filters.exercises.map((exercise) => EXERCISE_LABELS[exercise]).join(" and "));
    }
    const search = filters.search.trim();
    if (search) parts.push(`search “${search}”`);
    return parts.length > 0 ? parts.join(", ") : null;
  }, [filters, classOptions]);

  /* The drawers ------------------------------------------------------------ */

  const student = ranked.find((stats) => stats.userId === studentPanel.id) ?? null;
  // Without costs in the data, the column and its CSV export stay out too.
  const studentColumns = useMemo(
    () => (canSeeCosts ? STUDENT_COLUMNS : STUDENT_COLUMNS.filter((c) => c.id !== "credits")),
    [canSeeCosts]
  );
  const shownStudentColumns = useMemo(
    () => options.studentColumns.filter((id) => studentColumns.some((c) => c.id === id)),
    [options.studentColumns, studentColumns]
  );
  const studentWorksheets = useMemo(
    () =>
      worksheets
        .filter((worksheet) => worksheet.userId === studentPanel.id)
        .sort(
          (a, b) => Date.parse(lastActivity(b) ?? "") - Date.parse(lastActivity(a) ?? "")
        ),
    [worksheets, studentPanel.id]
  );
  // The session's owner comes from any worksheet of it, even one the filters leave out.
  const anyOfSession = all.find((worksheet) => worksheet.sessionId === sessionPanel.id);
  const session = anyOfSession ? { id: anyOfSession.sessionId, title: anyOfSession.title } : null;
  const sessionWorksheets = worksheets
    .filter((worksheet) => worksheet.sessionId === sessionPanel.id)
    .sort((a, b) => REPORT_LEVELS.indexOf(a.level) - REPORT_LEVELS.indexOf(b.level));

  /* Actions ---------------------------------------------------------------- */

  const patch = (changes: Partial<PracticeFilters>) =>
    setFilters((previous) => ({ ...previous, ...changes }));

  const chooseRange = (range: RangePreset) => {
    // A custom period opens on the last thirty days, so its date boxes say something.
    if (range === "custom" && !filters.from && !filters.to) {
      const today = hktDay(new Date(now).toISOString());
      patch({ range, from: shiftDay(today, -29), to: today });
    } else {
      patch({ range });
    }
  };

  const exportCsv = (kind: "students" | "scores") => {
    const count = kind === "students" ? sortedStudents.length : sortedRows.length;
    const csv =
      kind === "students"
        ? studentsCsv(sortedStudents, shownStudentColumns)
        : scoresCsv(sortedRows, options.scoreColumns);
    const noun =
      kind === "students"
        ? count === 1
          ? "student"
          : "students"
        : count === 1
          ? "score"
          : "scores";
    const filename = csvFilename(kind);
    downloadCsv(filename, csv);
    toast.success(`Exported ${count} ${noun} to ${filename}`);
  };

  /* Loading and empty states ----------------------------------------------- */

  if (!report) {
    return error ? (
      <Card>
        <CardContent className="flex flex-col items-center gap-3 py-10 text-center">
          <p className="text-sm text-muted-foreground">{error}</p>
          <Button variant="outline" size="sm" onClick={onRetry}>
            Try again
          </Button>
        </CardContent>
      </Card>
    ) : (
      <PracticeSkeleton />
    );
  }

  if (report.worksheets.length === 0) {
    return (
      <Card>
        <CardContent>
          <EmptyNote icon={Gamepad2} title="No online practice yet">
            <p>Scores appear here as soon as a student finishes a practice game on a worksheet.</p>
          </EmptyNote>
        </CardContent>
      </Card>
    );
  }

  const noScores = (
    <Card>
      <CardContent>
        <EmptyNote
          icon={ListChecks}
          title={narrowing ? "No scores match these filters" : "No scores yet"}
        >
          {narrowing ? (
            <>
              <p>Widen the period or clear a filter to see more.</p>
              <Button variant="outline" size="sm" onClick={() => setFilters(DEFAULT_FILTERS)}>
                <X className="size-3.5" aria-hidden />
                Clear filters
              </Button>
            </>
          ) : (
            <p>Scores appear once a student finishes a practice game.</p>
          )}
        </EmptyNote>
      </CardContent>
    </Card>
  );

  /* The report ------------------------------------------------------------- */

  // When the numbers on screen were fetched, and the way to fetch them again.
  const refresh = (
    <p className="flex items-center gap-1 text-xs text-muted-foreground">
      {error && <span className="mr-1 text-destructive">Couldn’t refresh ·</span>}
      {updatedAt !== null && <>Updated {formatHktTime(new Date(updatedAt).toISOString())} · </>}
      <button
        type="button"
        onClick={onRetry}
        disabled={loading}
        className="inline-flex items-center gap-1 rounded outline-none hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring/50 disabled:opacity-50"
      >
        <RefreshCw className={cn("size-3", loading && "animate-spin")} aria-hidden />
        Refresh
      </button>
    </p>
  );

  return (
    <div className="space-y-4">
      {/* One bar for everything the admin acts on, which stays in view while
          the page scrolls on a large screen: what to look for, which view, and
          what to do with it. */}
      <Card className="gap-3 py-3 lg:sticky lg:top-20 lg:z-20 lg:shadow-sm">
        <CardContent className="space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            {/* Narrow enough to share a row with the period on a phone. */}
            <div className="relative min-w-[180px] flex-1">
              <Search
                className="pointer-events-none absolute top-1/2 left-3 size-4 -translate-y-1/2 text-muted-foreground"
                aria-hidden
              />
              <Input
                type="search"
                value={filters.search}
                onChange={(event) => patch({ search: event.target.value })}
                placeholder="Search student, email or session title…"
                aria-label="Search students, emails and session titles"
                className="pl-9"
              />
            </div>
            <Select
              items={RANGE_OPTIONS}
              value={filters.range}
              onValueChange={(value) => chooseRange(value as RangePreset)}
            >
              <SelectTrigger className="w-[130px] sm:w-[150px]" aria-label="Period">
                <CalendarRange className="size-4 text-muted-foreground" aria-hidden />
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {RANGE_OPTIONS.map((option) => (
                  <SelectItem key={option.value} value={option.value}>
                    {option.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
            {filters.range === "custom" && (
              <div className="flex items-center gap-1.5">
                <Input
                  type="date"
                  aria-label="From day"
                  className="w-[136px]"
                  value={filters.from}
                  min={bounds?.min}
                  max={filters.to || bounds?.max}
                  onChange={(event) => patch({ from: event.target.value })}
                />
                <span className="text-xs text-muted-foreground">to</span>
                <Input
                  type="date"
                  aria-label="To day"
                  className="w-[136px]"
                  value={filters.to}
                  min={filters.from || bounds?.min}
                  max={bounds?.max}
                  onChange={(event) => patch({ to: event.target.value })}
                />
              </div>
            )}
            {classOptions.length > 0 && (
              <Select
                value={filters.classId}
                items={{ "": "All Classes", ...Object.fromEntries(classOptions.map((c) => [c.id, c.name] as const)) }}
                onValueChange={(value) => patch({ classId: value ?? "" })}
              >
                <SelectTrigger className="w-[150px]" aria-label="Class">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="">All Classes</SelectItem>
                  {classOptions.map((c) => (
                    <SelectItem key={c.id} value={c.id}>
                      {c.name}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            )}
            {canSeeCosts && (
              <Select
                value={filters.audience}
                onValueChange={(value) =>
                  patch({ audience: (value ?? "all") as PracticeFilters["audience"] })
                }
              >
                <SelectTrigger className="w-[130px]" aria-label="Who">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="all">Students &amp; teachers</SelectItem>
                  <SelectItem value="students">Students</SelectItem>
                  <SelectItem value="teachers">Teachers</SelectItem>
                </SelectContent>
              </Select>
            )}
            <div className="ml-auto flex flex-wrap items-center gap-2">
              <Segmented label="View" value={view} onChange={setView} options={VIEWS} />
              {view !== "overview" && (
                <>
                  <Button
                    variant="outline"
                    size="sm"
                    onClick={() => exportCsv(view === "students" ? "students" : "scores")}
                  >
                    <Download className="size-3.5" aria-hidden />
                    Export CSV
                  </Button>
                  <Button variant="outline" size="sm" onClick={() => setCustomiseOpen(true)}>
                    <SlidersHorizontal className="size-3.5" aria-hidden />
                    Customise
                  </Button>
                </>
              )}
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
            <ChipGroup label="Version">
              <FilterChip active={filters.levels.length === 0} onClick={() => patch({ levels: [] })}>
                All
              </FilterChip>
              {REPORT_LEVELS.map((level) => (
                <FilterChip
                  key={level}
                  active={filters.levels.includes(level)}
                  color={LEVEL_COLOR[level]}
                  onClick={() =>
                    patch({ levels: toggleSelection(filters.levels, REPORT_LEVELS, level) })
                  }
                >
                  {LEVEL_LABEL[level]}
                </FilterChip>
              ))}
            </ChipGroup>
            <ChipGroup label="Exercise">
              <FilterChip
                active={filters.exercises.length === 0}
                onClick={() => patch({ exercises: [] })}
              >
                All
              </FilterChip>
              {REPORT_EXERCISES.map((exercise) => (
                <FilterChip
                  key={exercise}
                  active={filters.exercises.includes(exercise)}
                  color={EXERCISE_COLOR[exercise]}
                  onClick={() =>
                    patch({
                      exercises: toggleSelection(filters.exercises, REPORT_EXERCISES, exercise),
                    })
                  }
                >
                  {EXERCISE_LABELS[exercise]}
                </FilterChip>
              ))}
            </ChipGroup>
            {narrowing && (
              <Button
                variant="ghost"
                size="xs"
                className="text-muted-foreground"
                onClick={() => setFilters(DEFAULT_FILTERS)}
              >
                <X className="size-3" aria-hidden />
                Clear filters
              </Button>
            )}
            <div className="ml-auto flex flex-wrap items-center gap-x-5 gap-y-2">
              {refresh}
            </div>
          </div>
        </CardContent>
      </Card>

      <div className="space-y-4">
        {view === "overview" && (
          <PracticeOverview
            worksheets={worksheets}
            rows={rows}
            students={ranked}
            options={options}
            onOptions={updateOptions}
            onSeeStudents={() => setView("students")}
          />
        )}
        {view === "students" &&
          (sortedStudents.length === 0 ? (
            noScores
          ) : (
            <div className="space-y-2">
              {/* How to rank is the table's business, so it sits with the table. */}
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Segmented
                  label="Rank students by"
                  value={isMetric(studentSort.key) ? studentSort.key : ""}
                  onChange={(metric) => setStudentSort({ key: metric, desc: true })}
                  options={RANK_BY}
                />
                <p className="text-xs text-muted-foreground">
                  {count(sortedStudents.length, "student")} · {count(rows.length, "best score")}
                </p>
              </div>
              <StudentsTable
                key={JSON.stringify([filters, studentSort])}
                students={sortedStudents}
                columns={shownStudentColumns}
                density={options.density}
                sort={studentSort}
                onSort={setStudentSort}
                onOpen={studentPanel.show}
              />
            </div>
          ))}
        {view === "scores" &&
          (sortedRows.length === 0 ? (
            noScores
          ) : (
            <div className="space-y-2">
              <p className="text-xs text-muted-foreground">
                {count(rows.length, "best score")} from {count(ranked.length, "student")}
              </p>
              <ScoresTable
                key={JSON.stringify([filters, scoreSort])}
                rows={sortedRows}
                columns={options.scoreColumns}
                density={options.density}
                sort={scoreSort}
                onSort={setScoreSort}
                onOpen={sessionPanel.show}
              />
            </div>
          ))}
      </div>

      {/* Both panels are always mounted, so that they keep their content while closing. */}
      <StudentDrawer
        open={studentPanel.open}
        student={student}
        worksheets={studentWorksheets}
        scope={scope}
        canSeeCosts={canSeeCosts}
        onClose={() => studentPanel.hide(studentPanel.id ?? "")}
        onClosed={studentPanel.forget}
        onOpenSession={sessionPanel.show}
      />
      <SessionDrawer
        open={sessionPanel.open}
        session={session}
        owner={
          anyOfSession
            ? {
                userId: anyOfSession.userId,
                userName: anyOfSession.userName,
                email: anyOfSession.email,
              }
            : null
        }
        worksheets={sessionWorksheets}
        scope={scope}
        onClose={() => sessionPanel.hide(sessionPanel.id ?? "")}
        onClosed={sessionPanel.forget}
        onOpenStudent={studentPanel.show}
        onOpenDiscussion={(sessionId) => {
          sessionPanel.hide(sessionId);
          onOpenSession(sessionId);
        }}
      />

      <Sheet open={customiseOpen} onOpenChange={setCustomiseOpen}>
        <SheetContent className="gap-0 data-[side=right]:w-full data-[side=right]:sm:max-w-sm">
          <SheetHeader className="border-b">
            <SheetTitle>Customise the report</SheetTitle>
            <SheetDescription>Remembered by this browser.</SheetDescription>
          </SheetHeader>
          <div className="min-h-0 flex-1 space-y-6 overflow-y-auto p-4">
            <section>
              <h3 className="text-sm font-semibold">Row density</h3>
              <Segmented
                className="mt-2"
                label="Row density"
                value={options.density}
                onChange={(density) => updateOptions({ density })}
                options={DENSITIES}
              />
            </section>
            <ColumnList
              table="Students table"
              columns={studentColumns}
              shown={shownStudentColumns}
              onToggle={(studentColumns) => updateOptions({ studentColumns })}
            />
            <ColumnList
              table="Scores table"
              columns={SCORE_COLUMNS}
              shown={options.scoreColumns}
              onToggle={(scoreColumns) => updateOptions({ scoreColumns })}
            />
          </div>
          <div className="border-t p-4">
            <Button variant="outline" className="w-full" onClick={resetOptions}>
              <RotateCcw className="size-4" aria-hidden />
              Reset to defaults
            </Button>
          </div>
        </SheetContent>
      </Sheet>
    </div>
  );
}

/** A labelled row of filter chips. */
function ChipGroup({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div role="group" aria-label={label} className="flex flex-wrap items-center gap-1.5">
      <span className="mr-0.5 text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </div>
  );
}
