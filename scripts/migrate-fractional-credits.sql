-- Allow fractional credits (e.g. 0.2 per listen-aloud click).
ALTER TABLE "credits" ALTER COLUMN "balance" TYPE NUMERIC(12,1);
ALTER TABLE "credits" ALTER COLUMN "monthlyBalance" TYPE NUMERIC(12,1);
ALTER TABLE "credit_transactions" ALTER COLUMN "amount" TYPE NUMERIC(12,1);
ALTER TABLE "credit_transactions" ALTER COLUMN "monthlyAmount" TYPE NUMERIC(12,1);
