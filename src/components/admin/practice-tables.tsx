"use client";

import { useState } from "react";
import { Play, Trophy } from "lucide-react";
import { Stars } from "@/components/practice/practice-ui";
import { Pagination } from "@/components/admin-pagination";
import {
  EXERCISE_COLOR,
  ExerciseScore,
  LevelBadge,
  RankBadge,
  ScorePill,
  SortHeader,
  StudentAvatar,
} from "@/components/admin/practice-ui";
import {
  SCORE_COLUMNS,
  STUDENT_COLUMNS,
  type Density,
  type ScoreColumn,
  type StudentColumn,
} from "@/components/admin/practice-options";
import { EXERCISE_LABELS, starsFor } from "@/lib/worksheet/practice";
import {
  formatHkt,
  nextSort,
  type RankMetric,
  type ScoreRow,
  type ScoreSortKey,
  type SortState,
  type StudentSortKey,
  type StudentStats,
} from "@/lib/worksheet/report-stats";
import { cn, formatCredits } from "@/lib/utils";
import type { WorksheetExercise } from "@/types";

/* Shared -------------------------------------------------------------------- */

/** What changes between a comfortable and a compact row. */
const DENSITY = {
  comfortable: { cell: "p-3", name: "text-sm", detail: "text-xs" },
  compact: { cell: "px-3 py-1.5", name: "text-[13px]", detail: "text-[11px]" },
} as const;
type RowSize = (typeof DENSITY)[Density];

/** Columns that read better from A to Z; every other one starts from the top. */
const LOWEST_FIRST = new Set<string>(["name", "userName", "title", "level", "exercise"]);

/** What there is to resume, as a chip. */
const RESUME_CHIP =
  "inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-xs font-medium whitespace-nowrap text-amber-800 dark:bg-amber-950/60 dark:text-amber-300";

const ROW = "cursor-pointer border-b transition-colors last:border-0 hover:bg-muted/30";

const who = (stats: { userName: string | null; email: string | null }): string =>
  stats.userName || stats.email || "Unknown";

/** A student's avatar, name and email: how both tables start their rows. */
function StudentCell({
  stats,
  size,
}: {
  stats: { userId: string; userName: string | null; email: string | null };
  size: RowSize;
}) {
  return (
    <span className="flex min-w-[180px] items-center gap-2.5">
      <StudentAvatar name={stats.userName} email={stats.email} seed={stats.userId} />
      <span className="min-w-0">
        <span className={cn("block truncate font-medium", size.name)}>{who(stats)}</span>
        <span className={cn("block truncate text-muted-foreground", size.detail)}>
          {stats.email ?? ""}
        </span>
      </span>
    </span>
  );
}

/** An exercise as its colour and its name. */
function ExerciseCell({ exercise }: { exercise: WorksheetExercise }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span
        className="size-2 shrink-0 rounded-full"
        style={{ backgroundColor: EXERCISE_COLOR[exercise] }}
        aria-hidden
      />
      {EXERCISE_LABELS[exercise]}
    </span>
  );
}

/** The rows of the current page, counting from one when the page is out of range. */
function pageOf<T>(items: T[], page: number, pageSize: number): { first: number; rows: T[] } {
  const safe = Math.min(Math.max(1, page), Math.max(1, Math.ceil(items.length / pageSize)));
  const first = (safe - 1) * pageSize;
  return { first, rows: items.slice(first, first + pageSize) };
}

/* Students ------------------------------------------------------------------ */

const isMetric = (key: string): key is RankMetric =>
  key === "average" || key === "xp" || key === "scores";

interface StudentsTableProps {
  /** In the order of `sort`. */
  students: StudentStats[];
  columns: readonly StudentColumn[];
  density: Density;
  sort: SortState<StudentSortKey>;
  onSort: (sort: SortState<StudentSortKey>) => void;
  /** Opens the student's detail. */
  onOpen: (userId: string) => void;
}

/** One row per student: how they did on each exercise, and what they have to show for it. */
export function StudentsTable({
  students,
  columns,
  density,
  sort,
  onSort,
  onOpen,
}: StudentsTableProps) {
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const size = DENSITY[density];
  const show = (id: StudentColumn) => columns.includes(id);
  // A row's number is a ranking only while the table is sorted by one of them.
  const ranked = isMetric(sort.key);
  const { first, rows } = pageOf(students, page, pageSize);
  const click = (key: string) =>
    onSort(nextSort(sort, key as StudentSortKey, !LOWEST_FIRST.has(key)));

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full border-collapse text-sm" style={{ minWidth: 720 }}>
          <thead>
            <tr className="border-b bg-muted/50">
              {show("rank") && (
                <th className={cn(size.cell, "w-12 font-medium text-muted-foreground")}>#</th>
              )}
              {STUDENT_COLUMNS.filter((column) => show(column.id)).map((column) =>
                column.id === "rank" ? null : (
                  <SortHeader
                    key={column.id}
                    label={column.label}
                    sortKey={column.id}
                    sort={sort}
                    onSort={click}
                    className={size.cell}
                  />
                )
              )}
            </tr>
          </thead>
          <tbody>
            {rows.map((student, index) => {
              const rank = first + index + 1;
              return (
                <tr key={student.userId} onClick={() => onOpen(student.userId)} className={ROW}>
                  {show("rank") && (
                    <td className={size.cell}>
                      {ranked ? (
                        <RankBadge rank={rank} />
                      ) : (
                        <span className="tabular-nums text-muted-foreground">{rank}</span>
                      )}
                    </td>
                  )}
                  {show("student") && (
                    <td className={size.cell}>
                      <StudentCell stats={student} size={size} />
                    </td>
                  )}
                  {(["blanks", "scramble", "matching"] as const).map(
                    (exercise) =>
                      show(exercise) && (
                        <td key={exercise} className={size.cell}>
                          <ExerciseScore exercise={exercise} percent={student.byExercise[exercise]} />
                        </td>
                      )
                  )}
                  {show("average") && (
                    <td className={cn(size.cell, "whitespace-nowrap")}>
                      {student.average === null ? (
                        <span className="text-muted-foreground">—</span>
                      ) : (
                        <span className="inline-flex items-center gap-1.5">
                          <span className="font-heading text-base font-semibold tabular-nums">
                            {student.average}%
                          </span>
                          <Stars count={starsFor(student.average)} size="size-3.5" />
                        </span>
                      )}
                    </td>
                  )}
                  {show("scores") && <td className={cn(size.cell, "tabular-nums")}>{student.scores}</td>}
                  {show("xp") && (
                    <td className={cn(size.cell, "whitespace-nowrap")}>
                      <span className="block tabular-nums">{student.xp.toLocaleString("en-HK")}</span>
                      {student.xp > 0 && student.bestRank && (
                        <span
                          className={cn(
                            "mt-0.5 flex items-center gap-1 text-amber-700 dark:text-amber-300",
                            size.detail
                          )}
                        >
                          <Trophy className="size-3" aria-hidden />
                          {student.bestRank}
                        </span>
                      )}
                    </td>
                  )}
                  {show("lastPlayedAt") && (
                    <td className={cn(size.cell, "whitespace-nowrap text-muted-foreground")}>
                      {student.lastPlayedAt ? formatHkt(student.lastPlayedAt) : "—"}
                    </td>
                  )}
                  {show("inProgress") && (
                    <td className={cn(size.cell, "whitespace-nowrap")}>
                      {student.inProgress > 0 ? (
                        <span className={RESUME_CHIP}>
                          <Play className="size-3" aria-hidden />
                          {student.inProgress} to resume
                        </span>
                      ) : (
                        <span className="text-muted-foreground">—</span>
                      )}
                    </td>
                  )}
                  {show("credits") && (
                    <td className={cn(size.cell, "tabular-nums")}>
                      {formatCredits(student.tutorCredits)}
                    </td>
                  )}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <Pagination
        total={students.length}
        pageSize={pageSize}
        currentPage={page}
        onPageChange={setPage}
        onPageSizeChange={(next) => {
          setPageSize(next);
          setPage(1);
        }}
      />
    </div>
  );
}

/* Scores -------------------------------------------------------------------- */

interface ScoresTableProps {
  /** In the order of `sort`. */
  rows: ScoreRow[];
  columns: readonly ScoreColumn[];
  density: Density;
  sort: SortState<ScoreSortKey>;
  onSort: (sort: SortState<ScoreSortKey>) => void;
  /** Opens the session's detail. */
  onOpen: (sessionId: string) => void;
}

/** One row per recorded best score. */
export function ScoresTable({ rows, columns, density, sort, onSort, onOpen }: ScoresTableProps) {
  const [page, setPage] = useState(1);
  const [pageSize, setPageSize] = useState(20);
  const size = DENSITY[density];
  const show = (id: ScoreColumn) => columns.includes(id);
  const pageRows = pageOf(rows, page, pageSize).rows;
  const click = (key: string) =>
    onSort(nextSort(sort, key as ScoreSortKey, !LOWEST_FIRST.has(key)));

  return (
    <div className="space-y-2">
      <div className="overflow-x-auto rounded-lg border">
        <table className="w-full border-collapse text-sm" style={{ minWidth: 680 }}>
          <thead>
            <tr className="border-b bg-muted/50">
              {SCORE_COLUMNS.filter((column) => show(column.id)).map((column) => (
                <SortHeader
                  key={column.id}
                  label={column.label}
                  sortKey={column.id}
                  sort={sort}
                  onSort={click}
                  className={size.cell}
                />
              ))}
            </tr>
          </thead>
          <tbody>
            {pageRows.map((row) => (
              <tr
                key={`${row.sessionId}:${row.level}:${row.exercise}`}
                onClick={() => onOpen(row.sessionId)}
                className={ROW}
              >
                {show("student") && (
                  <td className={size.cell}>
                    <StudentCell stats={row} size={size} />
                  </td>
                )}
                {show("title") && (
                  <td className={cn(size.cell, "max-w-[360px]")}>
                    <button
                      type="button"
                      onClick={(event) => {
                        event.stopPropagation();
                        onOpen(row.sessionId);
                      }}
                      className={cn("text-left font-medium break-words hover:underline", size.name)}
                    >
                      {row.title}
                    </button>
                  </td>
                )}
                {show("level") && (
                  <td className={cn(size.cell, "whitespace-nowrap")}>
                    <LevelBadge level={row.level} />
                  </td>
                )}
                {show("exercise") && (
                  <td className={size.cell}>
                    <ExerciseCell exercise={row.exercise} />
                  </td>
                )}
                {show("percent") && (
                  <td className={size.cell}>
                    <ScorePill percent={row.percent} stars />
                  </td>
                )}
                {show("points") && (
                  <td className={cn(size.cell, "whitespace-nowrap tabular-nums")}>
                    {row.points} / {row.max}
                  </td>
                )}
                {show("playedAt") && (
                  <td className={cn(size.cell, "whitespace-nowrap text-muted-foreground")}>
                    {formatHkt(row.playedAt)}
                  </td>
                )}
                {show("xp") && (
                  <td className={cn(size.cell, "tabular-nums")}>
                    {row.worksheet.xp.toLocaleString("en-HK")}
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <Pagination
        total={rows.length}
        pageSize={pageSize}
        currentPage={page}
        onPageChange={setPage}
        onPageSizeChange={(next) => {
          setPageSize(next);
          setPage(1);
        }}
      />
    </div>
  );
}
