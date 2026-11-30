-- Credits spent on listen-aloud clicks in a session's study notes.
ALTER TABLE "discussion_sessions" ADD COLUMN IF NOT EXISTS "playbackCreditsUsed" NUMERIC(12,1) NOT NULL DEFAULT 0;
