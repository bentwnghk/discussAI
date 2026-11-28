-- Monthly credits for special-access users (SPECIAL_ACCESS_EMAILS / SPECIAL_MONTHLY_CREDITS).
--
-- credits.monthlyBalance: this month's grant. It is spent before "balance" and
-- whatever is left when "monthlyPeriod" (YYYY-MM, Hong Kong time) changes is
-- discarded; it never carries over. "balance" (welcome + purchased credits) is
-- unaffected by the reset.
ALTER TABLE "credits" ADD COLUMN IF NOT EXISTS "monthlyBalance" INTEGER NOT NULL DEFAULT 0;
ALTER TABLE "credits" ADD COLUMN IF NOT EXISTS "monthlyPeriod" VARCHAR(7);

-- Per transaction: the part of "amount" that came from (or went back to) the
-- monthly grant, and the month that grant belonged to, so refunds return
-- credits to the pool they were taken from.
ALTER TABLE "credit_transactions" ADD COLUMN IF NOT EXISTS "monthlyAmount" INTEGER NOT NULL DEFAULT 0;
ALTER TABLE "credit_transactions" ADD COLUMN IF NOT EXISTS "monthlyPeriod" VARCHAR(7);
