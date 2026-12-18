import { db } from "@/lib/db";
import {
  credits,
  creditTransactions,
  purchases,
  schools,
  users,
} from "@/lib/db/schema";
import { eq, sql, and, inArray } from "drizzle-orm";
import { getSpecialMonthlyCredits, isSpecialAccessEmail } from "@/lib/special-access";

const WELCOME_CREDITS = parseInt(process.env.WELCOME_CREDITS || "20", 10);
const GENERATION_COST = parseInt(process.env.GENERATION_COST || "10", 10);
const RESPONSE_COST = parseInt(process.env.RESPONSE_COST || "2", 10);

const TTS_PLAYBACK_COST = Number(process.env.TTS_PLAYBACK_COST ?? "0.2");

/** Credits are stored with one decimal place; round away float noise. */
function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

export function getTtsPlaybackCost() {
  return Number.isFinite(TTS_PLAYBACK_COST) && TTS_PLAYBACK_COST >= 0
    ? round1(TTS_PLAYBACK_COST)
    : 0.2;
}

export function getPracticeCoachCost() {
  const value = Number(process.env.PRACTICE_COACH_COST ?? "0.1");
  return Number.isFinite(value) && value >= 0 ? round1(value) : 0.1;
}

export function getGenerationCost() {
  return GENERATION_COST;
}

export function getResponseCost() {
  return RESPONSE_COST;
}

export function getAdjustCost(sessionType: "discussion" | "response") {
  const override = parseInt(
    (sessionType === "response"
      ? process.env.ADJUST_RESPONSE_COST
      : process.env.ADJUST_COST) || "",
    10
  );
  if (Number.isFinite(override) && override >= 0) return override;
  return sessionType === "response" ? RESPONSE_COST : GENERATION_COST;
}

export function getWorksheetCost(sessionType: "discussion" | "response") {
  const override = parseInt(
    (sessionType === "response"
      ? process.env.WORKSHEET_RESPONSE_COST
      : process.env.WORKSHEET_COST) || "",
    10
  );
  if (Number.isFinite(override) && override >= 0) return override;
  return sessionType === "response" ? 2 : 5;
}

export function getWelcomeCredits() {
  return WELCOME_CREDITS;
}

export async function ensureCreditsRecord(userId: string): Promise<void> {
  const existing = await db
    .select({ userId: credits.userId })
    .from(credits)
    .where(eq(credits.userId, userId));

  if (existing.length === 0) {
    await db.insert(credits).values({
      userId,
      balance: WELCOME_CREDITS,
    });
    await db.insert(creditTransactions).values({
      userId,
      amount: WELCOME_CREDITS,
      type: "welcome_bonus",
      description: `Welcome bonus: ${WELCOME_CREDITS} free credits`,
    });
  }
}

/** Transaction handle passed to `db.transaction` callbacks. */
type DbTransaction = Parameters<Parameters<typeof db.transaction>[0]>[0];

// The monthly grant is issued and reset by calendar month in Hong Kong time,
// the time zone the app uses for all displayed dates.
const monthlyPeriodFormatter = new Intl.DateTimeFormat("en-US", {
  timeZone: "Asia/Hong_Kong",
  year: "numeric",
  month: "2-digit",
});

/** The current "YYYY-MM" monthly period, in the credits time zone. */
function getCurrentMonthlyPeriod(): string {
  const parts = monthlyPeriodFormatter.formatToParts(new Date());
  const year = parts.find((part) => part.type === "year")?.value ?? "";
  const month = parts.find((part) => part.type === "month")?.value ?? "";
  return `${year}-${month}`;
}

export interface CreditSummary {
  /** Total spendable credits: purchased and welcome credits plus the current month's grant. */
  balance: number;
  /** Part of `balance` that is this month's special-access grant. It resets next month. */
  monthlyBalance: number;
}

/** A user's credits row, joined with the email that decides special access. */
interface CreditsRow {
  balance: number;
  monthlyBalance: number;
  monthlyGrant: number;
  monthlyPeriod: string | null;
  email: string;
}

/** Loads a user's credits row with a row lock, so concurrent deductions cannot overspend. */
async function lockCreditsRow(
  tx: DbTransaction,
  userId: string
): Promise<CreditsRow | undefined> {
  const [row] = await tx
    .select({
      balance: credits.balance,
      monthlyBalance: credits.monthlyBalance,
      monthlyGrant: credits.monthlyGrant,
      monthlyPeriod: credits.monthlyPeriod,
      email: users.email,
    })
    .from(credits)
    .innerJoin(users, eq(users.id, credits.userId))
    .where(eq(credits.userId, userId))
    .for("update", { of: credits });
  return row;
}

/** The app connection, or a transaction handle: both can run the reads below. */
type Executor = typeof db | DbTransaction;

/**
 * The credits this user should hold for the current month: the larger of the
 * school's `monthlyCredits` and the SPECIAL_ACCESS_EMAILS grant, so nobody
 * loses credits when a school is created for their domain. `schoolName` is set
 * when the school's grant is the one that wins, for the ledger description.
 * `executor` must be the transaction's handle when called inside one — a
 * global query would queue behind the open transaction on PGlite's single
 * connection and deadlock.
 */
export async function resolveMonthlyGrant(
  userId: string,
  executor: Executor = db
): Promise<{ amount: number; schoolName: string | null }> {
  const [row] = await executor
    .select({
      email: users.email,
      schoolCredits: schools.monthlyCredits,
      schoolName: schools.name,
    })
    .from(users)
    .leftJoin(schools, eq(users.schoolId, schools.id))
    .where(eq(users.id, userId))
    .limit(1);

  if (!row) return { amount: 0, schoolName: null };
  const special = isSpecialAccessEmail(row.email) ? getSpecialMonthlyCredits() : 0;
  const schoolCredits = row.schoolCredits ?? 0;
  if (schoolCredits > special) {
    return { amount: round1(schoolCredits), schoolName: row.schoolName };
  }
  return { amount: special, schoolName: null };
}

/**
 * Moves the user's monthly credits onto the current month: leftover credits from
 * the previous month are discarded (they never carry over) and this month's
 * grant is added again. Does nothing once the row is already on the current
 * month. Updates `row` to match. The row must be locked.
 */
async function rolloverMonthlyCredits(
  tx: DbTransaction,
  userId: string,
  row: CreditsRow
): Promise<void> {
  const period = getCurrentMonthlyPeriod();
  if (row.monthlyPeriod === period) return;

  if (row.monthlyBalance > 0) {
    await tx.insert(creditTransactions).values({
      userId,
      amount: -row.monthlyBalance,
      monthlyAmount: row.monthlyBalance,
      monthlyPeriod: row.monthlyPeriod,
      type: "monthly_reset",
      description: `Unused monthly credits expired (${row.monthlyPeriod})`,
    });
  }

  const { amount: granted, schoolName } = await resolveMonthlyGrant(userId, tx);
  await tx
    .update(credits)
    .set({
      monthlyPeriod: period,
      monthlyBalance: granted,
      monthlyGrant: granted,
      updatedAt: new Date(),
    })
    .where(eq(credits.userId, userId));

  if (granted > 0) {
    await tx.insert(creditTransactions).values({
      userId,
      amount: granted,
      monthlyAmount: granted,
      monthlyPeriod: period,
      type: "monthly_grant",
      description: schoolName
        ? `Monthly credits for ${period} (${schoolName})`
        : `Monthly credits for ${period}`,
    });
  }

  row.monthlyPeriod = period;
  row.monthlyBalance = granted;
  row.monthlyGrant = granted;
}

/**
 * Applies a grant change that is not a month rollover: a raise to the school's
 * grant, or the user joining or leaving a school mid-month. A raise tops the
 * difference up at once (the next balance read, deduction or sign-in runs
 * this); a lowering waits for the 1st, so credits are never clawed back.
 */
export async function refreshMonthlyGrant(userId: string): Promise<void> {
  await db.transaction(async (tx) => {
    const row = await lockCreditsRow(tx, userId);
    if (!row) return;

    const period = getCurrentMonthlyPeriod();
    if (row.monthlyPeriod !== period) {
      await rolloverMonthlyCredits(tx, userId, row);
      return;
    }

    const { amount: target, schoolName } = await resolveMonthlyGrant(userId, tx);
    const currentGrant = row.monthlyGrant;
    if (target <= currentGrant) return;

    const delta = round1(target - currentGrant);
    await tx
      .update(credits)
      .set({
        monthlyBalance: sql`${credits.monthlyBalance} + ${delta}`,
        monthlyGrant: target,
        updatedAt: new Date(),
      })
      .where(eq(credits.userId, userId));
    row.monthlyBalance = round1(row.monthlyBalance + delta);
    row.monthlyGrant = target;

    await tx.insert(creditTransactions).values({
      userId,
      amount: delta,
      monthlyAmount: delta,
      monthlyPeriod: period,
      type: "monthly_grant",
      description: schoolName
        ? `Monthly credits topped up (${schoolName})`
        : "Monthly credits topped up",
    });
  });
}

/**
 * Re-runs the grant for every member of a school, after its `monthlyCredits`
 * changed. Raises land at once; lowerings are no-ops here and take effect at
 * the next rollover.
 */
export async function applySchoolGrantChange(schoolId: string): Promise<void> {
  const members = await db
    .select({ id: users.id })
    .from(users)
    .where(eq(users.schoolId, schoolId));
  for (const member of members) {
    await refreshMonthlyGrant(member.id).catch((error) => {
      console.error("School grant refresh error:", error);
    });
  }
}

/** Run on sign-in, so a new month's grant is in place before the user does anything else. */
export async function syncMonthlyCredits(userId: string): Promise<void> {
  await db.transaction(async (tx) => {
    const row = await lockCreditsRow(tx, userId);
    if (row) await rolloverMonthlyCredits(tx, userId, row);
  });
}

export async function getCreditSummary(userId: string): Promise<CreditSummary> {
  return db.transaction(async (tx) => {
    const row = await lockCreditsRow(tx, userId);
    if (!row) return { balance: 0, monthlyBalance: 0 };

    await rolloverMonthlyCredits(tx, userId, row);
    return {
      balance: round1(row.balance + row.monthlyBalance),
      monthlyBalance: row.monthlyBalance,
    };
  });
}

export async function deductCredits(
  userId: string,
  amount: number,
  description: string,
  type: "generation" | "tts_playback" | "practice_coach" = "generation"
): Promise<{ success: boolean; balance: number; transactionId?: string; error?: string }> {
  return db.transaction(async (tx) => {
    const row = await lockCreditsRow(tx, userId);

    if (!row) {
      return { success: false, balance: 0, error: "No credits record found" };
    }

    await rolloverMonthlyCredits(tx, userId, row);

    const available = round1(row.balance + row.monthlyBalance);
    if (available < amount) {
      return {
        success: false,
        balance: available,
        error: "Insufficient credits",
      };
    }

    // Monthly credits expire at the end of the month, so they are spent first.
    const fromMonthly = Math.min(row.monthlyBalance, amount);
    const fromBalance = round1(amount - fromMonthly);
    const period = getCurrentMonthlyPeriod();
    await tx
      .update(credits)
      .set({
        balance: sql`${credits.balance} - ${fromBalance}`,
        monthlyBalance: sql`${credits.monthlyBalance} - ${fromMonthly}`,
        updatedAt: new Date(),
      })
      .where(eq(credits.userId, userId));

    const [txn] = await tx.insert(creditTransactions).values({
      userId,
      amount: -amount,
      monthlyAmount: fromMonthly,
      monthlyPeriod: fromMonthly > 0 ? period : null,
      type,
      description,
    }).returning({ id: creditTransactions.id });

    return { success: true, balance: round1(available - amount), transactionId: txn.id };
  });
}

/**
 * Monthly credits that refunding `amount` for a generation should give back to
 * the monthly pool: only what the generation took from it, and only while its
 * monthly period is still current (earlier grants have already expired).
 */
function monthlyRefundAmount(
  txn: { monthlyAmount: number; monthlyPeriod: string | null },
  amount: number
): number {
  if (txn.monthlyPeriod !== getCurrentMonthlyPeriod()) return 0;
  return Math.min(txn.monthlyAmount, amount);
}

async function applyRefund(
  tx: DbTransaction,
  userId: string,
  amount: number,
  toMonthly: number,
  description: string
): Promise<void> {
  await tx
    .update(credits)
    .set({
      balance: sql`${credits.balance} + ${round1(amount - toMonthly)}`,
      monthlyBalance: sql`${credits.monthlyBalance} + ${toMonthly}`,
      updatedAt: new Date(),
    })
    .where(eq(credits.userId, userId));

  await tx.insert(creditTransactions).values({
    userId,
    amount,
    monthlyAmount: toMonthly,
    monthlyPeriod: toMonthly > 0 ? getCurrentMonthlyPeriod() : null,
    type: "refund",
    description,
  });
}

/**
 * Pass `generationId` (the transaction id returned by `deductCredits`) whenever
 * the refunded deduction is known: the credits then go back to the pool they
 * were taken from instead of becoming permanent credits.
 */
export async function refundCredits(
  userId: string,
  amount: number,
  description: string,
  generationId?: string
): Promise<void> {
  await db.transaction(async (tx) => {
    let toMonthly = 0;
    if (generationId) {
      const [txn] = await tx
        .select()
        .from(creditTransactions)
        .where(
          and(
            eq(creditTransactions.id, generationId),
            eq(creditTransactions.userId, userId)
          )
        );
      if (txn) toMonthly = monthlyRefundAmount(txn, amount);
    }
    await applyRefund(tx, userId, amount, toMonthly, description);
  });
}

export async function addCreditsFromPurchase(
  userId: string,
  amount: number,
  stripeSessionId: string,
  stripePaymentIntentId: string | null,
  planName: string,
  amountHKD: number
): Promise<void> {
  await db.transaction(async (tx) => {
    const [existing] = await tx
      .select({ id: purchases.id })
      .from(purchases)
      .where(eq(purchases.stripeSessionId, stripeSessionId));

    if (existing) {
      await tx
        .update(purchases)
        .set({ status: "completed", stripePaymentIntentId })
        .where(eq(purchases.stripeSessionId, stripeSessionId));
    } else {
      await tx.insert(purchases).values({
        userId,
        stripeSessionId,
        stripePaymentIntentId,
        planName,
        creditsAmount: amount,
        amountHKD,
        status: "completed",
      });
    }

    await tx
      .update(credits)
      .set({
        balance: sql`${credits.balance} + ${amount}`,
        updatedAt: new Date(),
      })
      .where(eq(credits.userId, userId));

    await tx.insert(creditTransactions).values({
      userId,
      amount,
      type: "purchase",
      description: `Purchased ${amount} credits (${planName})`,
      stripeSessionId,
    });
  });
}

export async function markPurchaseFailed(
  stripeSessionId: string
): Promise<void> {
  await db
    .update(purchases)
    .set({ status: "failed" })
    .where(eq(purchases.stripeSessionId, stripeSessionId));
}

export async function createPendingPurchase(
  userId: string,
  stripeSessionId: string,
  planName: string,
  creditsAmount: number,
  amountHKD: number
): Promise<void> {
  await db.insert(purchases).values({
    userId,
    stripeSessionId,
    planName,
    creditsAmount,
    amountHKD,
    status: "pending",
  });
}

export async function getUserPurchases(userId: string) {
  return db
    .select()
    .from(purchases)
    .where(eq(purchases.userId, userId))
    .orderBy(sql`${purchases.createdAt} DESC`);
}

/** Monthly credit grants and expiries, newest first, for the credits page. */
export async function getUserMonthlyLedger(userId: string) {
  return db
    .select()
    .from(creditTransactions)
    .where(
      and(
        eq(creditTransactions.userId, userId),
        inArray(creditTransactions.type, ["monthly_grant", "monthly_reset"])
      )
    )
    // type as tie-break: a reset and its re-grant share the same timestamp.
    .orderBy(sql`${creditTransactions.createdAt} DESC`, creditTransactions.type);
}

export async function getUserUsageHistory(userId: string) {
  return db
    .select()
    .from(creditTransactions)
    .where(
      and(
        eq(creditTransactions.userId, userId),
        inArray(creditTransactions.type, ["generation", "tts_playback", "practice_coach", "refund"])
      )
    )
    .orderBy(sql`${creditTransactions.createdAt} DESC`);
}

export async function refundLastGeneration(
  userId: string
): Promise<{ refunded: boolean; reason?: string }> {
  const [lastGen] = await db
    .select()
    .from(creditTransactions)
    .where(
      and(
        eq(creditTransactions.userId, userId),
        eq(creditTransactions.type, "generation")
      )
    )
    .orderBy(sql`${creditTransactions.createdAt} DESC`)
    .limit(1);

  if (!lastGen) {
    return { refunded: false, reason: "No generation transaction found" };
  }

  const [existing] = await db
    .select({ id: creditTransactions.id })
    .from(creditTransactions)
    .where(eq(creditTransactions.description, `Refund for ${lastGen.id}`));

  if (existing) {
    return { refunded: false, reason: "Already refunded" };
  }

  const refundAmount = Math.abs(lastGen.amount);
  await refundCredits(
    userId,
    refundAmount,
    `Refund for ${lastGen.id}`,
    lastGen.id
  );
  return { refunded: true };
}

export async function refundGeneration(
  userId: string,
  transactionId: string
): Promise<{ refunded: boolean; reason?: string }> {
  const [txn] = await db
    .select()
    .from(creditTransactions)
    .where(
      and(
        eq(creditTransactions.id, transactionId),
        eq(creditTransactions.userId, userId),
        eq(creditTransactions.type, "generation")
      )
    );

  if (!txn) {
    return { refunded: false, reason: "Transaction not found" };
  }

  const [existing] = await db
    .select({ id: creditTransactions.id })
    .from(creditTransactions)
    .where(eq(creditTransactions.description, `Refund for ${transactionId}`));

  if (existing) {
    return { refunded: false, reason: "Already refunded" };
  }

  const refundAmount = Math.abs(txn.amount);
  await refundCredits(
    userId,
    refundAmount,
    `Refund for ${transactionId}`,
    transactionId
  );
  return { refunded: true };
}
