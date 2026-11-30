ALTER TABLE "credit_transactions" ALTER COLUMN "amount" SET DATA TYPE numeric(12, 1);--> statement-breakpoint
ALTER TABLE "credit_transactions" ALTER COLUMN "monthlyAmount" SET DATA TYPE numeric(12, 1);--> statement-breakpoint
ALTER TABLE "credits" ALTER COLUMN "balance" SET DATA TYPE numeric(12, 1);--> statement-breakpoint
ALTER TABLE "credits" ALTER COLUMN "monthlyBalance" SET DATA TYPE numeric(12, 1);