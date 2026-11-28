-- Level-adjusted (simpler / advanced) versions of a saved session, keyed by level.
-- Each value: { level, transcript, learningNotes, audioUrl, charactersCount, createdAt }
ALTER TABLE discussion_sessions
ADD COLUMN IF NOT EXISTS "adjustedVersions" JSONB;

-- Voice used for individual responses, so adjusted audio keeps the same voice.
ALTER TABLE discussion_sessions
ADD COLUMN IF NOT EXISTS "ttsVoice" VARCHAR(100);
