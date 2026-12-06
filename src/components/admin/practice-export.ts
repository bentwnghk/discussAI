"use client";

import {
  SCORE_COLUMNS,
  STUDENT_COLUMNS,
  type ColumnDef,
  type ScoreColumn,
  type StudentColumn,
} from "@/components/admin/practice-options";
import { hktDay, type ScoreRow, type StudentStats } from "@/lib/worksheet/report-stats";

export type CsvCell = string | number | null | undefined;

/** A cell as CSV writes it. */
function csvCell(value: CsvCell): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "";
  let text = value;
  // A name or title that starts like a spreadsheet formula would run when the file is opened.
  if (/^[=+\-@\t\r]/.test(text)) text = `'${text}`;
  return /[",\r\n]/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/** Rows as CSV: a header row and Windows line endings, the dialect every spreadsheet opens. */
export function toCsv(
  header: readonly string[],
  rows: readonly (readonly CsvCell[])[]
): string {
  return [header, ...rows].map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n";
}

/** Saves CSV as a file, with the mark that tells Excel the text is UTF-8. */
export function downloadCsv(filename: string, csv: string): void {
  const url = URL.createObjectURL(
    new Blob(["\uFEFF" + csv], { type: "text/csv;charset=utf-8" })
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  URL.revokeObjectURL(url);
}

/** A table as CSV: the columns it is showing, in its order, and any that cannot be hidden. */
function tableCsv<T, K extends string>(
  rows: readonly T[],
  columns: readonly ColumnDef<T, K>[],
  shown: readonly K[]
): string {
  const visible = columns.filter((column) => shown.includes(column.id) || column.required);
  const header = visible.flatMap((column) => column.csvLabels ?? [column.label]);
  const body = rows.map((row, index) => visible.flatMap((column) => column.value(row, index)));
  return toCsv(header, body);
}

export const studentsCsv = (
  students: readonly StudentStats[],
  shown: readonly StudentColumn[]
): string => tableCsv(students, STUDENT_COLUMNS, shown);

export const scoresCsv = (
  rows: readonly ScoreRow[],
  shown: readonly ScoreColumn[]
): string => tableCsv(rows, SCORE_COLUMNS, shown);

/** `practice-students-2026-12-06.csv`, dated where the students are. */
export function csvFilename(kind: "students" | "scores"): string {
  return `practice-${kind}-${hktDay(new Date().toISOString())}.csv`;
}
