-- Worksheets generated from a saved session, keyed by content level
-- (original / simpler / advanced). Each value holds the answers for every
-- exercise: { level, createdAt, blanks, prompts, matching }.
-- Their credit cost is added to "adjustmentsCreditsUsed".
ALTER TABLE discussion_sessions
ADD COLUMN IF NOT EXISTS "worksheets" JSONB;
