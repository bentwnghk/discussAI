-- One row per signed-in session. A session is accepted only while its row
-- exists and has not expired, which is how MAX_CONCURRENT_SESSIONS ends the
-- oldest sessions when a user signs in again.
-- Sessions issued before this migration end at their next request: sign in again.
CREATE TABLE IF NOT EXISTS "user_sessions" (
  "id" UUID PRIMARY KEY,
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW(),
  "expiresAt" TIMESTAMP NOT NULL
);

CREATE INDEX IF NOT EXISTS "idx_user_sessions_userId" ON "user_sessions"("userId");
