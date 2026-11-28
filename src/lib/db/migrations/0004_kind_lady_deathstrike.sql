ALTER TABLE "discussion_sessions" ADD COLUMN "ttsVoice" varchar(100);--> statement-breakpoint
ALTER TABLE "discussion_sessions" ADD COLUMN "adjustedVersions" jsonb;--> statement-breakpoint
ALTER TABLE "discussion_sessions" ADD COLUMN "adjustmentsCreditsUsed" integer DEFAULT 0 NOT NULL;