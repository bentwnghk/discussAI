import NextAuth from "next-auth";
import Google from "next-auth/providers/google";
import { DrizzleAdapter } from "@auth/drizzle-adapter";
import { db } from "@/lib/db";
import { users, accounts, verificationTokens, signInLogs } from "@/lib/db/schema";
import { ensureCreditsRecord, syncMonthlyCredits } from "@/lib/db/credits";
import { isAdminEmail } from "@/lib/admin";
import { isSpecialAccessEmail } from "@/lib/special-access";

export const { handlers, auth, signIn, signOut } = NextAuth({
  adapter: DrizzleAdapter(db, {
    usersTable: users,
    accountsTable: accounts,
    verificationTokensTable: verificationTokens,
  }),
  session: { strategy: "jwt" },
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
  },
  callbacks: {
    async jwt({ token, user }) {
      if (user) {
        token.id = user.id;
        token.isAdmin = isAdminEmail(user.email);
        token.isSpecialAccess = isSpecialAccessEmail(user.email);
      }
      return token;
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
      return session;
    },
  },
  trustHost: true,
});
