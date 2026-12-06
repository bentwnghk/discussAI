-- Credits spent on the online practice tutor (hints, feedback, answer checks).
ALTER TABLE "discussion_sessions" ADD COLUMN IF NOT EXISTS "practiceCreditsUsed" NUMERIC(12,1) NOT NULL DEFAULT 0;
