-- The session a copy was kept from on /listen ("Keep as mine"); NULL otherwise.
-- Deliberately no foreign key: deleting the original must not touch the copies.
-- Unique per user, so a session can be kept only once (also under concurrent clicks).
ALTER TABLE "discussion_sessions" ADD COLUMN IF NOT EXISTS "sourceSessionId" UUID;
CREATE UNIQUE INDEX IF NOT EXISTS "idx_discussion_sessions_source" ON "discussion_sessions"("userId", "sourceSessionId") WHERE "sourceSessionId" IS NOT NULL;
