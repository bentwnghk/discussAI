import {
  pgTable,
  text,
  timestamp,
  uuid,
  varchar,
  integer,
  real,
  jsonb,
  primaryKey,
  boolean,
  numeric,
} from "drizzle-orm/pg-core";
import { sql } from "drizzle-orm";

/**
 * A school. Its listed email domains place users in it at sign-in (see
 * src/lib/db/staff.ts), and `monthlyCredits` is the grant each member receives
 * at the start of every month (see src/lib/db/credits.ts).
 */
export const schools = pgTable("schools", {
  id: uuid("id").primaryKey().defaultRandom(),
  name: varchar("name", { length: 200 }).notNull(),
  // Lower-case email domains ("school.edu.hk"). A domain belongs to one school.
  domains: text("domains")
    .array()
    .notNull()
    .default(sql`'{}'::text[]`),
  monthlyCredits: numeric("monthlyCredits", {
    precision: 12,
    scale: 1,
    mode: "number",
  }).notNull().default(0),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
  updatedAt: timestamp("updatedAt", { mode: "date" }).defaultNow().notNull(),
});

export const users = pgTable("user", {
  id: uuid("id").primaryKey().defaultRandom(),
  name: text("name"),
  email: text("email").notNull().unique(),
  emailVerified: timestamp("emailVerified", { mode: "date" }),
  image: text("image"),
  apiKey: text("apiKey"),
  // super-admin | admin | teacher | student (src/lib/roles.ts). ADMIN_EMAIL
  // users are super-admins whatever this column says (src/lib/db/staff.ts).
  role: varchar("role", { length: 20 }).notNull().default("student"),
  schoolId: uuid("schoolId").references(() => schools.id, {
    onDelete: "set null",
  }),
  // Set when an admin removes the user from a school, so the domain rule at
  // sign-in cannot put them back; cleared when a school is assigned again.
  schoolManuallyRemoved: boolean("schoolManuallyRemoved")
    .notNull()
    .default(false),
  banned: boolean("banned").notNull().default(false),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});

export const accounts = pgTable("account", {
  id: uuid("id").primaryKey().defaultRandom(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  type: varchar("type", { length: 255 }).notNull(),
  provider: varchar("provider", { length: 255 }).notNull(),
  providerAccountId: varchar("providerAccountId", { length: 255 }).notNull(),
  refresh_token: text("refresh_token"),
  access_token: text("access_token"),
  expires_at: integer("expires_at"),
  token_type: varchar("token_type", { length: 255 }),
  scope: text("scope"),
  id_token: text("id_token"),
  session_state: text("session_state"),
});

export const sessions = pgTable("session", {
  sessionToken: varchar("sessionToken", { length: 255 }).primaryKey(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  expires: timestamp("expires", { mode: "date" }).notNull(),
});

export const verificationTokens = pgTable(
  "verification_token",
  {
    identifier: varchar("identifier", { length: 255 }).notNull(),
    token: varchar("token", { length: 255 }).notNull(),
    expires: timestamp("expires", { mode: "date" }).notNull(),
  },
  (t) => [primaryKey({ columns: [t.identifier, t.token] })]
);

/** A class of one school, taught by one teacher (src/lib/db/classes.ts). */
export const classes = pgTable("classes", {
  id: uuid("id").primaryKey().defaultRandom(),
  schoolId: uuid("schoolId")
    .notNull()
    .references(() => schools.id, { onDelete: "cascade" }),
  name: varchar("name", { length: 100 }).notNull(),
  // Optional year label, e.g. "Form 4" (src/types/index.ts: class form).
  form: varchar("form", { length: 50 }),
  teacherId: uuid("teacherId").references(() => users.id, {
    onDelete: "set null",
  }),
  // The code in a /join/[code] link. Students on the school's domains join
  // themselves with it (src/lib/db/classes.ts: joinClassByCode).
  joinCode: varchar("joinCode", { length: 12 }).notNull().unique(),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});

/** A student's membership of a class; a student may be in several classes. */
export const classMembers = pgTable(
  "class_members",
  {
    classId: uuid("classId")
      .notNull()
      .references(() => classes.id, { onDelete: "cascade" }),
    studentId: uuid("studentId")
      .notNull()
      .references(() => users.id, { onDelete: "cascade" }),
    joinedAt: timestamp("joinedAt", { mode: "date" }).defaultNow().notNull(),
  },
  (t) => [primaryKey({ columns: [t.classId, t.studentId] })]
);

export const discussionSessions = pgTable("discussion_sessions", {
  id: uuid("id").primaryKey().defaultRandom(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  title: varchar("title", { length: 500 }).notNull(),
  sessionType: varchar("sessionType", { length: 20 }).notNull().default("discussion"),
  dialogueMode: varchar("dialogueMode", { length: 20 }).notNull(),
  inputMethod: varchar("inputMethod", { length: 20 }).notNull(),
  inputText: text("inputText"),
  transcript: jsonb("transcript").notNull(),
  learningNotes: jsonb("learningNotes").notNull(),
  audioUrl: text("audioUrl"),
  ttsVoice: varchar("ttsVoice", { length: 100 }),
  adjustedVersions: jsonb("adjustedVersions"),
  worksheets: jsonb("worksheets"),
  accessCode: varchar("accessCode", { length: 8 }).unique(),
  // The session this one was kept from on /listen; NULL for one generated here.
  sourceSessionId: uuid("sourceSessionId"),
  charactersCount: integer("charactersCount").notNull().default(0),
  ttsCostHKD: real("ttsCostHKD").notNull().default(0),
  usedOwnApiKey: boolean("usedOwnApiKey").notNull().default(false),
  creditsUsed: integer("creditsUsed"),
  adjustmentsCreditsUsed: integer("adjustmentsCreditsUsed").notNull().default(0),
  playbackCreditsUsed: numeric("playbackCreditsUsed", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  // Credits spent on the online practice tutor (hints, feedback, answer checks).
  practiceCreditsUsed: numeric("practiceCreditsUsed", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  lastAdjustedAt: timestamp("lastAdjustedAt", { mode: "date" }),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});

export const credits = pgTable("credits", {
  userId: uuid("userId")
    .primaryKey()
    .references(() => users.id, { onDelete: "cascade" }),
  balance: numeric("balance", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  // Monthly grant for special-access users (SPECIAL_ACCESS_EMAILS) and for
  // members of a school with monthlyCredits. Spent before `balance`; whatever
  // is left when "monthlyPeriod" (YYYY-MM) changes is discarded.
  monthlyBalance: numeric("monthlyBalance", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  // What this month's grant was. A raise to the school's grant tops the
  // difference up mid-month; a lowering waits for the next period.
  monthlyGrant: numeric("monthlyGrant", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  monthlyPeriod: varchar("monthlyPeriod", { length: 7 }),
  updatedAt: timestamp("updatedAt", { mode: "date" }).defaultNow().notNull(),
});

export const creditTransactions = pgTable("credit_transactions", {
  id: uuid("id").primaryKey().defaultRandom(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  amount: numeric("amount", { precision: 12, scale: 1, mode: "number" }).notNull(),
  // Part of `amount` that came from / went back to the monthly grant (always >= 0),
  // so refunds return credits to the pool they were taken from. "monthlyPeriod"
  // is that pool's month (YYYY-MM); NULL when no monthly credits were involved.
  monthlyAmount: numeric("monthlyAmount", { precision: 12, scale: 1, mode: "number" }).notNull().default(0),
  monthlyPeriod: varchar("monthlyPeriod", { length: 7 }),
  type: varchar("type", { length: 30 }).notNull(),
  description: text("description"),
  stripeSessionId: text("stripeSessionId"),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});

export const signInLogs = pgTable("sign_in_logs", {
  id: uuid("id").primaryKey().defaultRandom(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  provider: varchar("provider", { length: 50 }).notNull(),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});

// One row per signed-in session (see src/lib/db/user-sessions.ts). A session is
// only accepted while its row exists and has not expired, which is how
// MAX_CONCURRENT_SESSIONS ends the oldest sessions on a new sign-in.
export const userSessions = pgTable("user_sessions", {
  // Random id carried in the JWT (token.sessionId). Auth.js's own `jti` claim
  // changes on every request, so it cannot identify a session.
  id: uuid("id").primaryKey(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
  // Sign-in time + SESSION_MAX_AGE: sessions never outlive this, however active.
  expiresAt: timestamp("expiresAt", { mode: "date" }).notNull(),
});

export const purchases = pgTable("purchases", {
  id: uuid("id").primaryKey().defaultRandom(),
  userId: uuid("userId")
    .notNull()
    .references(() => users.id, { onDelete: "cascade" }),
  stripeSessionId: text("stripeSessionId").notNull().unique(),
  stripePaymentIntentId: text("stripePaymentIntentId"),
  planName: varchar("planName", { length: 20 }).notNull(),
  creditsAmount: integer("creditsAmount").notNull(),
  amountHKD: real("amountHKD").notNull(),
  status: varchar("status", { length: 20 }).notNull().default("pending"),
  createdAt: timestamp("createdAt", { mode: "date" }).defaultNow().notNull(),
});
