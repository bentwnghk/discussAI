import NextAuth from "next-auth";
import Google from "next-auth/providers/google";
import { DrizzleAdapter } from "@auth/drizzle-adapter";
import type { JWT } from "next-auth/jwt";
import { db } from "@/lib/db";
import { users, accounts, verificationTokens, signInLogs } from "@/lib/db/schema";
import { ensureCreditsRecord, syncMonthlyCredits } from "@/lib/db/credits";
import {
  deleteUserSession,
  isUserSessionActive,
  registerUserSession,
} from "@/lib/db/user-sessions";
import { getMaxConcurrentSessions, getSessionMaxAgeSeconds } from "@/lib/session-security";
import { isAdminEmail } from "@/lib/admin";
import { isSpecialAccessEmail } from "@/lib/special-access";

// Read once: NextAuth builds its configuration when this module loads.
const SESSION_MAX_AGE_MS = getSessionMaxAgeSeconds() * 1000;
const MAX_CONCURRENT_SESSIONS = getMaxConcurrentSessions();

/** Records a session, so that the concurrent-session limit applies to it. */
async function trackSession(userId: string, startedAt: number): Promise<string> {
  const startedAtDate = new Date(startedAt);
  const sessionId = await registerUserSession({
    userId,
    startedAt: startedAtDate,
    expiresAt: new Date(startedAtDate.getTime() + SESSION_MAX_AGE_MS),
    maxSessions: MAX_CONCURRENT_SESSIONS,
  });
  // Signing in needs the database anyway, so this only happens when the
  // session table is missing. Refuse rather than hand out an untracked session.
  if (!sessionId) {
    throw new Error(
      "Could not record the session. Has scripts/migrate-add-user-sessions.sql been applied?"
    );
  }
  return sessionId;
}

/**
 * Runs for every request that carries a session cookie. NextAuth moves the
 * JWT's expiry forward on each of those requests, so the lifetime cap is
 * enforced against the sign-in time carried in the token instead. Returning
 * null ends the session: NextAuth clears the cookie and the user is signed out.
 */
async function validateSession(token: JWT): Promise<JWT | null> {
  const startedAt = token.sessionStartedAt;

  // Tokens issued before sessions were tracked carry no sign-in time.
  if (typeof startedAt !== "number") return null;
  if (Date.now() - startedAt >= SESSION_MAX_AGE_MS) return null;

  if (MAX_CONCURRENT_SESSIONS > 0) {
    // A session issued while the limit was off is untracked: it ends here.
    if (!token.sessionId) return null;
    // false: ended by a newer sign-in or a sign-out. null: could not check.
    if ((await isUserSessionActive(token.sessionId, token.id)) === false) {
      return null;
    }
  }

  return token;
}

export const { handlers, auth, signIn, signOut } = NextAuth({
  adapter: DrizzleAdapter(db, {
    usersTable: users,
    accountsTable: accounts,
    verificationTokensTable: verificationTokens,
  }),
  session: { strategy: "jwt", maxAge: SESSION_MAX_AGE_MS / 1000 },
  providers: [Google],
  pages: {
    signIn: "/login",
    error: "/auth/error",
  },
  events: {
    async signIn({ user, account }) {
      if (user.id) {
        await ensureCreditsRecord(user.id);
        // The monthly rollover is retried on every balance read and deduction, so
        // a failure here (e.g. the migration has not run yet) must not block sign-in.
        await syncMonthlyCredits(user.id).catch((error) => {
          console.error("Monthly credits sync error:", error);
        });
        await db.insert(signInLogs).values({
          userId: user.id,
          provider: account?.provider || "unknown",
        });
      }
    },
    async signOut(message) {
      // Releases the user's concurrent-session slot straight away.
      if (!("token" in message)) return;
      const token = message.token as JWT | null | undefined;
      if (token?.sessionId) await deleteUserSession(token.sessionId);
    },
  },
  callbacks: {
    async jwt({ token, user }) {
      if (user) {
        // Sign-in: remember when the session started, and record the session.
        token.id = user.id;
        token.isAdmin = isAdminEmail(user.email);
        token.isSpecialAccess = isSpecialAccessEmail(user.email);
        token.sessionStartedAt = Date.now();
        if (MAX_CONCURRENT_SESSIONS > 0 && user.id) {
          token.sessionId = await trackSession(user.id, token.sessionStartedAt);
        }
        return token;
      }
      return validateSession(token);
    },
    async session({ session, token }) {
      if (session.user && token.id) {
        session.user.id = token.id as string;
      }
      if (session.user) {
        (session.user as typeof session.user & { isAdmin?: boolean }).isAdmin =
          (token.isAdmin as boolean) ?? false;
        (session.user as typeof session.user & { isSpecialAccess?: boolean }).isSpecialAccess =
          (token.isSpecialAccess as boolean) ?? false;
      }
      // NextAuth reports an expiry that moves forward with every request; the
      // session really ends SESSION_MAX_AGE after sign-in.
      if (typeof token.sessionStartedAt === "number") {
        const endsAt = token.sessionStartedAt + SESSION_MAX_AGE_MS;
        if (Date.parse(session.expires) > endsAt) {
          // An ISO string under the JWT strategy (the type also allows Date).
          session.expires = new Date(endsAt).toISOString() as typeof session.expires;
        }
      }
      return session;
    },
  },
  trustHost: true,
});
