-- Accumulated credits spent on adjusted version generations (simpler/advanced)
-- for a session, so history can show the aggregate cost of the original
-- generation (creditsUsed) plus every level adjustment.
ALTER TABLE discussion_sessions
ADD COLUMN IF NOT EXISTS "adjustmentsCreditsUsed" INTEGER NOT NULL DEFAULT 0;

-- Note: costs of adjustments made before this column existed are not
-- backfilled. credit_transactions rows have no session linkage (descriptions
-- are generic, e.g. 'Level adjustment (advanced) - discussion'), so historical
-- adjustment costs cannot be reliably reconstructed per session.
