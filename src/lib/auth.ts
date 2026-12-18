import NextAuth from "next-auth";
import Google from "next-auth/providers/google";
import { DrizzleAdapter } from "@auth/drizzle-adapter";
import type { JWT } from "next-auth/jwt";
import { db } from "@/lib/db";
import { accounts, signInLogs, users, verificationTokens } from "@/lib/db/schema";
import { ensureCreditsRecord, syncMonthlyCredits } from "@/lib/db/credits";
import { isUserBanned, provisionUser } from "@/lib/db/staff";
import {
  deleteUserSession,
  isUserSessionActive,
  registerUserSession,
} from "@/lib/db/user-sessions";
import {
  getMaxConcurrentSessions,
  getSessionMaxAgeSeconds,
} from "@/lib/session-security";

// Read once: NextAuth builds its configuration when this module loads.
const SESSION_MAX_AGE_MS = getSessionMaxAgeSeconds() * 1000;
const MAX_CONCURRENT_SESSIONS = getMaxConcurrentSessions();

/**
 * Records a session, so that the concurrent-session limit applies to it — and
 * so that a ban or a role change can end it later. Every sign-in is recorded,
 * whatever the limit.
 */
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

  // Every session has a row. false: ended by a ban, a newer sign-in or a
  // sign-out. null: could not check (a database blip must not sign everyone
  // out, so the session survives).
  if ((await isUserSessionActive(token.sessionId, token.id)) === false) {
    return null;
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
  callbacks: {
    async signIn({ user }) {
      // Banned users are refused at sign-in. Returning false throws
      // AccessDenied, which lands on the error page. The check itself must
      // never fail the sign-in: a transient database error fails open.
      try {
        if (user.id && (await isUserBanned(user.id))) return false;
      } catch (error) {
        console.error("Sign-in ban check failed; failing open:", error);
      }
      return true;
    },
    async jwt({ token, user }) {
      if (user) {
        // Sign-in: remember when the session started, and record the session.
        if (!user.id) {
          // Without an id the adapter gave nothing to track: refuse loudly
          // rather than issue a session that its first request would end.
          throw new Error("Sign-in returned no user id.");
        }
        token.id = user.id;
        token.sessionStartedAt = Date.now();
        token.sessionId = await trackSession(user.id, token.sessionStartedAt);
        return token;
      }
      return validateSession(token);
    },
    async session({ session, token }) {
      // The cookie carries identity only. Role, school and classes are read
      // from the database where they are needed (root layout, API routes), so
      // a change shows on the next page load without a new sign-in.
      if (session.user && token.id) {
        session.user.id = token.id as string;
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
  events: {
    async signIn({ user, account }) {
      if (user.id) {
        await ensureCreditsRecord(user.id);
        // Role and school provisioning runs before the monthly sync, so a
        // school assigned by this sign-in is granted its credits right away.
        // Neither step may block the sign-in: failures are logged.
        await provisionUser(user.id, user.email);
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
      const sessionId = token?.sessionId;
      if (sessionId) await deleteUserSession(sessionId);
    },
  },
  trustHost: true,
});
