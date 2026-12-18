"use client";

import type { ReactNode } from "react";
import { MessageSquare, Play, Trophy, Zap } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { ACCENTS, Stars } from "@/components/practice/practice-ui";
import {
  ExerciseScore,
  LevelBadge,
  ScorePill,
  StudentAvatar,
} from "@/components/admin/practice-ui";
import { EXERCISE_LABELS, rankFor, starsFor } from "@/lib/worksheet/practice";
import { REPORT_EXERCISES } from "@/lib/worksheet/report";
import {
  formatHkt,
  formatHktDay,
  lastActivity,
  type StudentStats,
} from "@/lib/worksheet/report-stats";
import { cn, formatCredits } from "@/lib/utils";
import type { PracticeReportWorksheet, WorksheetExercise } from "@/types";

/* Shared -------------------------------------------------------------------- */

/**
 * A side panel that slides in from the right, with a fixed header and a
 * scrolling body. `onClose` is asked for as soon as it starts closing and
 * `onClosed` once it has gone, so the caller can keep what it shows until the
 * end of the exit.
 */
function Drawer({
  open,
  onClose,
  onClosed,
  wide = false,
  title,
  description,
  children,
  footer,
}: {
  open: boolean;
  onClose: () => void;
  onClosed: () => void;
  wide?: boolean;
  title: ReactNode;
  description: ReactNode;
  children: ReactNode;
  footer?: ReactNode;
}) {
  return (
    <Sheet
      open={open}
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      onOpenChangeComplete={(next) => {
        if (!next) onClosed();
      }}
    >
      <SheetContent
        className={cn(
          "gap-0 data-[side=right]:w-full data-[side=right]:sm:max-w-lg",
          wide && "data-[side=right]:sm:max-w-2xl"
        )}
      >
        <SheetHeader className="border-b pr-12">
          {title}
          {description}
        </SheetHeader>
        <div className="min-h-0 flex-1 space-y-5 overflow-y-auto p-4">{children}</div>
        {footer && <div className="border-t p-4">{footer}</div>}
      </SheetContent>
    </Sheet>
  );
}

/** One headline number of a student. */
function Stat({
  label,
  value,
  compact = false,
  children,
}: {
  label: string;
  value: string;
  /** For a value too long for the big type, such as a date. */
  compact?: boolean;
  children?: ReactNode;
}) {
  return (
    <div className="rounded-xl bg-muted/50 p-3">
      <p className="text-xs font-medium tracking-wide text-muted-foreground uppercase">{label}</p>
      <p
        className={cn(
          "mt-1.5 font-heading leading-none font-semibold whitespace-nowrap tabular-nums",
          compact ? "text-xl" : "text-2xl"
        )}
      >
        {value}
      </p>
      {children && (
        <div className="mt-2 flex items-center gap-1.5 text-xs text-muted-foreground">{children}</div>
      )}
    </div>
  );
}

/** Something to pick up again, as a chip. */
function ResumeChip({ count }: { count: number }) {
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2 py-0.5 text-xs font-medium text-amber-800 dark:bg-amber-950/60 dark:text-amber-300">
      <Play className="size-3" aria-hidden />
      {count === 1 ? "1 to resume" : `${count} to resume`}
    </span>
  );
}

/** One exercise of one worksheet: the best score, a run in progress, or both. */
function WorksheetScore({
  worksheet,
  exercise,
}: {
  worksheet: PracticeReportWorksheet;
  exercise: WorksheetExercise;
}) {
  const score = worksheet.scores[exercise];
  const paused = worksheet.paused.some((item) => item.exercise === exercise);
  if (!score || !paused) {
    return (
      <ExerciseScore exercise={exercise} percent={score ? score.percent : null} paused={paused} />
    );
  }
  // The best score is saved, and another run has been started since.
  return (
    <span className="inline-flex items-center gap-1.5">
      <ScorePill percent={score.percent} />
      <span
        title="Another run is in progress"
        className="inline-flex items-center gap-1 text-xs font-medium text-amber-800 dark:text-amber-300"
      >
        <Play className="size-3" aria-hidden />
        again
      </span>
    </span>
  );
}

/* A student ----------------------------------------------------------------- */

interface StudentDrawerProps {
  open: boolean;
  /** The student to show; kept until the panel has closed. */
  student: StudentStats | null;
  /** The student's worksheets in view, the latest activity first. */
  worksheets: PracticeReportWorksheet[];
  /** What the filters leave in, for a caption; null when they show everything. */
  scope: string | null;
  /** False for a teacher: the credit figure is not in their data. */
  canSeeCosts?: boolean;
  onClose: () => void;
  onClosed: () => void;
  onOpenSession: (sessionId: string) => void;
}

/** One student's results: the headline numbers, each exercise, and every session they practised. */
export function StudentDrawer({
  open,
  student,
  worksheets,
  scope,
  canSeeCosts = true,
  onClose,
  onClosed,
  onOpenSession,
}: StudentDrawerProps) {
  return (
    <Drawer
      open={open}
      onClose={onClose}
      onClosed={onClosed}
      wide
      title={
        student ? (
          <div className="flex items-center gap-3">
            <StudentAvatar
              size="lg"
              name={student.userName}
              email={student.email}
              seed={student.userId}
            />
            <SheetTitle className="truncate text-lg">
              {student.userName || student.email || "Unknown"}
            </SheetTitle>
          </div>
        ) : null
      }
      description={
        student ? (
          <SheetDescription className="truncate pl-[52px]">{student.email}</SheetDescription>
        ) : null
      }
    >
      {student && (
        <>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <Stat label="Average" value={student.average === null ? "—" : `${student.average}%`}>
              {student.average !== null && <Stars count={starsFor(student.average)} size="size-4" />}
            </Stat>
            <Stat label="XP" value={student.xp.toLocaleString("en-HK")}>
              {student.xp > 0 && student.bestRank && (
                <>
                  <Trophy className="size-3.5 text-amber-500" aria-hidden />
                  <span className="truncate">{student.bestRank}</span>
                </>
              )}
            </Stat>
            <Stat label="Best scores" value={String(student.scores)} />
            <Stat
              label="Last practised"
              compact
              value={student.lastPlayedAt ? formatHktDay(student.lastPlayedAt) : "—"}
            />
          </div>

          <div className="grid gap-3 sm:grid-cols-3">
            {REPORT_EXERCISES.map((exercise) => {
              const accent = ACCENTS[exercise];
              const average = student.byExercise[exercise];
              return (
                <div key={exercise} className={cn("rounded-xl p-3 ring-2", accent.soft, accent.ring)}>
                  <p className={cn("text-xs font-semibold", accent.text)}>
                    {EXERCISE_LABELS[exercise]}
                  </p>
                  <p className="mt-1 font-heading text-2xl leading-none font-semibold tabular-nums">
                    {average === null ? "—" : `${average}%`}
                  </p>
                  <p className="mt-1.5 text-xs text-muted-foreground">
                    {average === null ? "not played" : "average of best scores"}
                  </p>
                </div>
              );
            })}
          </div>

          <section>
            <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-sm font-semibold">Sessions</h3>
              <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                {canSeeCosts && (
                  <span>
                    AI tutor: {formatCredits(student.tutorCredits)} credits
                  </span>
                )}
                {student.inProgress > 0 && <ResumeChip count={student.inProgress} />}
              </p>
            </div>
            {worksheets.length === 0 ? (
              <p className="rounded-lg border border-dashed p-4 text-center text-sm text-muted-foreground">
                No worksheet of theirs is in view.
              </p>
            ) : (
              <div className="overflow-x-auto rounded-lg border">
                <table className="w-full border-collapse text-sm">
                  <thead>
                    <tr className="border-b bg-muted/50">
                      <th className="p-3 text-left font-medium text-muted-foreground">Session</th>
                      {REPORT_EXERCISES.map((exercise) => (
                        <th
                          key={exercise}
                          className="p-3 text-left text-xs font-medium text-muted-foreground"
                        >
                          {EXERCISE_LABELS[exercise]}
                        </th>
                      ))}
                      <th className="p-3 text-left font-medium text-muted-foreground">XP</th>
                      <th className="p-3 text-left font-medium text-muted-foreground">
                        Last activity
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    {worksheets.map((worksheet) => {
                      const touched = lastActivity(worksheet);
                      return (
                        <tr
                          key={`${worksheet.sessionId}:${worksheet.level}`}
                          className="border-b align-top last:border-0 hover:bg-muted/30"
                        >
                          <td className="max-w-[240px] p-3">
                            <button
                              type="button"
                              onClick={() => onOpenSession(worksheet.sessionId)}
                              className="text-left font-medium break-words hover:underline"
                            >
                              {worksheet.title}
                            </button>
                            <span className="mt-1.5 block">
                              <LevelBadge level={worksheet.level} />
                            </span>
                          </td>
                          {REPORT_EXERCISES.map((exercise) => (
                            <td key={exercise} className="p-3">
                              <WorksheetScore worksheet={worksheet} exercise={exercise} />
                            </td>
                          ))}
                          <td className="p-3 tabular-nums">{worksheet.xp}</td>
                          <td className="p-3 whitespace-nowrap text-muted-foreground">
                            {touched ? formatHkt(touched) : "—"}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            )}
          </section>

          {scope && <p className="text-xs text-muted-foreground">Showing {scope}.</p>}
        </>
      )}
    </Drawer>
  );
}

/* A session ----------------------------------------------------------------- */

export interface SessionOwner {
  userId: string;
  userName: string | null;
  email: string | null;
}

interface SessionDrawerProps {
  open: boolean;
  /** The session to show; kept until the panel has closed. */
  session: { id: string; title: string } | null;
  /** Who made the session; null when no worksheet of it is stored. */
  owner: SessionOwner | null;
  /** The session's worksheets in view, easiest version first. */
  worksheets: PracticeReportWorksheet[];
  /** What the filters leave in, for a caption; null when they show everything. */
  scope: string | null;
  onClose: () => void;
  onClosed: () => void;
  onOpenStudent: (userId: string) => void;
  /** Opens the discussion itself, as the Usage tab does. */
  onOpenDiscussion: (sessionId: string) => void;
}

/** One session's practice: each version's worksheet and how the student did on it. */
export function SessionDrawer({
  open,
  session,
  owner,
  worksheets,
  scope,
  onClose,
  onClosed,
  onOpenStudent,
  onOpenDiscussion,
}: SessionDrawerProps) {
  const ownerName = owner ? owner.userName || owner.email || "Unknown" : null;

  return (
    <Drawer
      open={open}
      onClose={onClose}
      onClosed={onClosed}
      title={session ? <SheetTitle className="text-lg">{session.title}</SheetTitle> : null}
      description={
        owner && ownerName ? (
          <SheetDescription>
            Practised by{" "}
            <button
              type="button"
              onClick={() => onOpenStudent(owner.userId)}
              className="font-medium text-foreground hover:underline"
            >
              {ownerName}
            </button>
          </SheetDescription>
        ) : null
      }
      footer={
        session ? (
          <Button onClick={() => onOpenDiscussion(session.id)} className="w-full sm:w-auto">
            <MessageSquare className="size-4" aria-hidden />
            Open the discussion
          </Button>
        ) : null
      }
    >
      {worksheets.length === 0 ? (
        <p className="rounded-lg border border-dashed p-6 text-center text-sm text-muted-foreground">
          No worksheet of this session is in view.
        </p>
      ) : (
        <ol className="space-y-3">
          {worksheets.map((worksheet) => {
            const touched = lastActivity(worksheet);
            const rank = rankFor(worksheet.xp);
            return (
              <li key={worksheet.level} className="rounded-xl border p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <LevelBadge level={worksheet.level} />
                  <span className="text-xs text-muted-foreground">
                    Worksheet made {formatHktDay(worksheet.createdAt)}
                  </span>
                </div>
                <div className="mt-3 grid gap-2 sm:grid-cols-3">
                  {REPORT_EXERCISES.map((exercise) => (
                    <div key={exercise} className="rounded-lg bg-muted/50 p-3">
                      <p className="mb-1.5 text-xs font-medium text-muted-foreground">
                        {EXERCISE_LABELS[exercise]}
                      </p>
                      <WorksheetScore worksheet={worksheet} exercise={exercise} />
                    </div>
                  ))}
                </div>
                <p className="mt-3 flex flex-wrap items-center gap-x-1.5 gap-y-1 text-xs text-muted-foreground">
                  <Zap className="size-3.5 text-amber-500" aria-hidden />
                  <span className="font-medium text-foreground tabular-nums">{worksheet.xp} XP</span>
                  <span>· {rank.title}</span>
                  <span>· last activity {touched ? formatHkt(touched) : "—"}</span>
                  {worksheet.paused.length > 0 && <ResumeChip count={worksheet.paused.length} />}
                </p>
              </li>
            );
          })}
        </ol>
      )}
      {scope && <p className="text-xs text-muted-foreground">Showing {scope}.</p>}
    </Drawer>
  );
}
