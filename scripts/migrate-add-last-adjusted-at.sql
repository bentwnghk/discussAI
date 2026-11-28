-- Timestamp of the most recent adjusted version generation for a session,
-- so history shows the date of the latest generation activity instead of
-- only the original creation date. Nullable: sessions without adjustments
-- keep displaying their createdAt.
ALTER TABLE discussion_sessions
ADD COLUMN IF NOT EXISTS "lastAdjustedAt" TIMESTAMP;
