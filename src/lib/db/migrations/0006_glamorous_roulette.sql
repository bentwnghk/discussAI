ALTER TABLE "credit_transactions" ADD COLUMN "monthlyAmount" integer DEFAULT 0 NOT NULL;--> statement-breakpoint
ALTER TABLE "credit_transactions" ADD COLUMN "monthlyPeriod" varchar(7);--> statement-breakpoint
ALTER TABLE "credits" ADD COLUMN "monthlyBalance" integer DEFAULT 0 NOT NULL;--> statement-breakpoint
ALTER TABLE "credits" ADD COLUMN "monthlyPeriod" varchar(7);