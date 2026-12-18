import { db } from "@/lib/db";
import { discussionSessions, users } from "@/lib/db/schema";
import { eq, and, desc, isNotNull, sql } from "drizzle-orm";
import { getGenerationCost, getResponseCost } from "@/lib/db/credits";
import { AUDIO_TTL_MS } from "@/lib/audio-ttl";
import { levelsWithoutAudio } from "@/lib/audio-file";
import { sessionScope, type StaffContext } from "@/lib/db/staff";
import type {
  AdjustedVersions,
  DialogueItem,
  LearningNotes,
  PracticeReportSource,
  SessionDetail,
  SessionSummary,
  SessionType,
  Worksheets,
  WorksheetSummaries,
} from "@/types";

/**
 * Only the columns the history list renders. Deliberately excludes inputText,
 * transcript, learningNotes and adjustedVersions: those can be tens to
 * hundreds of KB per session and are only needed by the session detail page.
 */
const summaryColumns = {
  id: discussionSessions.id,
  title: discussionSessions.title,
  sessionType: discussionSessions.sessionType,
  dialogueMode: discussionSessions.dialogueMode,
  inputMethod: discussionSessions.inputMethod,
  charactersCount: discussionSessions.charactersCount,
  ttsCostHKD: discussionSessions.ttsCostHKD,
  usedOwnApiKey: discussionSessions.usedOwnApiKey,
  creditsUsed: discussionSessions.creditsUsed,
  adjustmentsCreditsUsed: discussionSessions.adjustmentsCreditsUsed,
  playbackCreditsUsed: discussionSessions.playbackCreditsUsed,
  practiceCreditsUsed: discussionSessions.practiceCreditsUsed,
  lastAdjustedAt: discussionSessions.lastAdjustedAt,
  createdAt: discussionSessions.createdAt,
};

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * Lists a user's sessions, newest first, as lightweight summaries.
 * Dates are returned as ISO strings so the result is safe to serialize
 * to JSON or pass from a Server Component to a Client Component.
 */
export async function listSessionSummaries(
  userId: string,
  sessionType?: SessionType
): Promise<SessionSummary[]> {
  const conditions = [eq(discussionSessions.userId, userId)];
  if (sessionType) {
    conditions.push(eq(discussionSessions.sessionType, sessionType));
  }

  const sessions = await db
    .select(summaryColumns)
    .from(discussionSessions)
    .where(conditions.length === 1 ? conditions[0] : and(...conditions))
    .orderBy(desc(discussionSessions.createdAt));

  return sessions.map((session) => ({
    ...session,
    sessionType: session.sessionType as SessionType,
    lastAdjustedAt: session.lastAdjustedAt?.toISOString() ?? null,
    createdAt: session.createdAt.toISOString(),
  }));
}

/**
 * Adds `delta` to the session's practice tutor spend and returns the new total,
 * or null when there is no such session for that user (or delta is zero).
 * Clamped at zero so a refund can never push the total negative.
 */
export async function attributePracticeSpend(
  userId: string,
  sessionId: string,
  delta: number
): Promise<number | null> {
  if (delta === 0) return null;
  const [row] = await db
    .update(discussionSessions)
    .set({
      practiceCreditsUsed: sql`GREATEST(${discussionSessions.practiceCreditsUsed} + ${delta}, 0)`,
    })
    .where(
      and(eq(discussionSessions.id, sessionId), eq(discussionSessions.userId, userId))
    )
    .returning({ practiceCreditsUsed: discussionSessions.practiceCreditsUsed });
  return row?.practiceCreditsUsed ?? null;
}

/**
 * Every session that has a worksheet, with who owns it: what the dashboard's
 * practice report is built from. The large text and JSON columns stay in the
 * database, as in the history list; `worksheets` is read whole because the
 * scores, XP and paused runs sit inside it. Scoped to `viewer`: a super-admin
 * reads the whole table, an admin their school, a teacher their own classes'
 * students. Banned students' rows are left out.
 */
export async function listSessionsWithWorksheets(
  viewer?: StaffContext
): Promise<PracticeReportSource[]> {
  const conditions = [isNotNull(discussionSessions.worksheets)];
  if (viewer) {
    const scope = sessionScope(viewer);
    if (scope) conditions.push(scope);
    conditions.push(eq(users.banned, false));
  }

  return db
    .select({
      id: discussionSessions.id,
      title: discussionSessions.title,
      sessionType: discussionSessions.sessionType,
      userId: discussionSessions.userId,
      userName: users.name,
      email: users.email,
      worksheets: discussionSessions.worksheets,
      practiceCreditsUsed: discussionSessions.practiceCreditsUsed,
    })
    .from(discussionSessions)
    .innerJoin(users, eq(users.id, discussionSessions.userId))
    .where(and(...conditions))
    .orderBy(desc(discussionSessions.createdAt));
}

/** Only the creation times and best scores: the worksheets themselves stay on the server. */
export function summarizeWorksheets(worksheets: Worksheets | null): WorksheetSummaries {
  const summaries: WorksheetSummaries = {};
  for (const [level, worksheet] of Object.entries(worksheets ?? {})) {
    if (worksheet) {
      summaries[level as keyof WorksheetSummaries] = {
        createdAt: worksheet.createdAt,
        scores: worksheet.scores,
        xp: worksheet.xp,
      };
    }
  }
  return summaries;
}

/**
 * One of the user's sessions with its full content, or null when there is no
 * such session for that user. Shared by the session detail page and its API
 * route so both compute the derived cost and audio-expiry fields identically.
 */
export async function getSessionDetail(
  id: string,
  userId: string
): Promise<SessionDetail | null> {
  // A malformed id would otherwise reach the uuid comparison and fail there.
  if (!UUID_PATTERN.test(id)) return null;

  const [session] = await db
    .select()
    .from(discussionSessions)
    .where(
      and(
        eq(discussionSessions.id, id),
        eq(discussionSessions.userId, userId)
      )
    );

  if (!session) return null;

  const generationCost =
    session.creditsUsed ??
    (session.sessionType === "response"
      ? getResponseCost()
      : getGenerationCost());

  return {
    id: session.id,
    title: session.title,
    sessionType: session.sessionType as SessionType,
    dialogueMode: session.dialogueMode,
    inputMethod: session.inputMethod,
    charactersCount: session.charactersCount,
    ttsCostHKD: session.ttsCostHKD,
    usedOwnApiKey: session.usedOwnApiKey,
    creditsUsed: session.creditsUsed,
    adjustmentsCreditsUsed: session.adjustmentsCreditsUsed,
    playbackCreditsUsed: session.playbackCreditsUsed,
    practiceCreditsUsed: session.practiceCreditsUsed,
    lastAdjustedAt: session.lastAdjustedAt?.toISOString() ?? null,
    createdAt: session.createdAt.toISOString(),
    inputText: session.inputText,
    transcript: session.transcript as DialogueItem[],
    learningNotes: session.learningNotes as LearningNotes,
    audioUrl: session.audioUrl,
    ttsVoice: session.ttsVoice,
    adjustedVersions: session.adjustedVersions as AdjustedVersions | null,
    worksheets: summarizeWorksheets(session.worksheets as Worksheets | null),
    accessCode: session.accessCode,
    sourceSessionId: session.sourceSessionId,
    generationCost,
    totalCreditsUsed:
      Math.round(
        (generationCost +
          session.adjustmentsCreditsUsed +
          session.playbackCreditsUsed +
          session.practiceCreditsUsed) *
          10
      ) / 10,
    audioExpiresAt: session.audioUrl
      ? new Date(session.createdAt.getTime() + AUDIO_TTL_MS).toISOString()
      : null,
    levelsWithoutAudio: await levelsWithoutAudio(session),
  };
}
