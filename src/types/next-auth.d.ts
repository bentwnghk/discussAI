import { DefaultSession } from "next-auth";

declare module "next-auth" {
  interface Session {
    user: {
      id: string;
      isAdmin?: boolean;
      isSpecialAccess?: boolean;
    } & DefaultSession["user"];
  }
}

declare module "next-auth/jwt" {
  interface JWT {
    id?: string;
    isAdmin?: boolean;
    isSpecialAccess?: boolean;
    /** Row in user_sessions backing this session (see src/lib/db/user-sessions.ts). */
    sessionId?: string;
    /** Sign-in time, in milliseconds since the epoch. */
    sessionStartedAt?: number;
  }
}
