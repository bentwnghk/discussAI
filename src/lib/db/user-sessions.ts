import { randomUUID } from "crypto";
import {
  and,
  desc,
  eq,
  gt,
  lte,
  ne,
  notInArray,
  or,
  sql,
} from "drizzle-orm";import { db } from "@/lib/db";
import { userSessions } from "@/lib/db/schema";

const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

// The JWT is what keeps a user signed in, not these rows, so a failing query is
// logged rather than treated as a reason to sign the user out. In that state
// every request fails the same way, hence the rate limit.
let lastErrorLogAt = 0;

function reportSessionStoreError(error: unknown) {
  const now = Date.now();
  if (now - lastErrorLogAt < 60_000) return;
  lastErrorLogAt = now;
  console.error("Session store error:", error);
}

export interface RegisterUserSessionParams {
  userId: string;
  /** When the session started; the oldest sessions are the ones ended. */
  startedAt: Date;
  /** When the session ends regardless of activity (SESSION_MAX_AGE). */
  expiresAt: Date;
  maxSessions: number;
}

/**
 * Records a new session for `userId`. When `maxSessions` is above zero, the
 * user's oldest sessions are ended so that at most `maxSessions` remain, the
 * new one included; at or below zero there is no limit, and only expired
 * sessions are removed. Returns the new session's id, to be carried in the
 * session's JWT, or null if the session could not be recorded (the error is
 * logged).
 */
export async function registerUserSession({
  userId,
  startedAt,
  expiresAt,
  maxSessions,
}: RegisterUserSessionParams): Promise<string | null> {
  const sessionId = randomUUID();

  try {
    await db.transaction(async (tx) => {
      // One sign-in of a user at a time, so two of them cannot each keep a
      // session and go over the limit.
      await tx.execute(
        sql`SELECT pg_advisory_xact_lock(hashtext(${userId}::text))`
      );

      await tx
        .insert(userSessions)
        .values({ id: sessionId, userId, createdAt: startedAt, expiresAt });

      if (maxSessions <= 0) {
        // Unlimited: expired sessions still go, so they never pile up.
        await tx
          .delete(userSessions)
          .where(
            and(
              eq(userSessions.userId, userId),
              ne(userSessions.id, sessionId),
              lte(userSessions.expiresAt, sql`now()`)
            )
          );
        return;
      }

      // The newest other sessions that are still within their lifetime.
      const keep = tx
        .select({ id: userSessions.id })
        .from(userSessions)
        .where(
          and(
            eq(userSessions.userId, userId),
            ne(userSessions.id, sessionId),
            gt(userSessions.expiresAt, sql`now()`)
          )
        )
        .orderBy(desc(userSessions.createdAt))
        .limit(maxSessions - 1);

      // Expired sessions never count towards the limit, so they go as well.
      await tx
        .delete(userSessions)
        .where(
          and(
            eq(userSessions.userId, userId),
            ne(userSessions.id, sessionId),
            or(
              lte(userSessions.expiresAt, sql`now()`),
              notInArray(userSessions.id, keep)
            )
          )
        );
    });

    return sessionId;
  } catch (error) {
    reportSessionStoreError(error);
    return null;
  }
}

/**
 * Whether the session `sessionId` belongs to `userId` and has neither expired
 * nor been ended. `null` means the check could not be run (for example, the
 * table has not been migrated yet), which is not a reason to sign the user out.
 */
export async function isUserSessionActive(
  sessionId: string | undefined,
  userId: string | undefined
): Promise<boolean | null> {
  if (!userId || !sessionId || !UUID_PATTERN.test(sessionId)) return false;
  try {
    const rows = await db
      .select({ id: userSessions.id })
      .from(userSessions)
      .where(
        and(
          eq(userSessions.id, sessionId),
          eq(userSessions.userId, userId),
          gt(userSessions.expiresAt, sql`now()`)
        )
      )
      .limit(1);
    return rows.length > 0;
  } catch (error) {
    reportSessionStoreError(error);
    return null;
  }
}

/** Ends a single session, because the user signed out. */
export async function deleteUserSession(sessionId: string): Promise<void> {
  try {
    await db
      .delete(userSessions)
      .where(eq(userSessions.id, sessionId));
  } catch (error) {
    reportSessionStoreError(error);
  }
}

/** Removes every session past its lifetime; returns how many. */
export async function deleteExpiredUserSessions(): Promise<number> {
  try {
    const rows = await db
      .delete(userSessions)
      .where(lte(userSessions.expiresAt, sql`now()`))
      .returning({ id: userSessions.id });
    return rows.length;
  } catch (error) {
    reportSessionStoreError(error);
    return 0;
  }
}
