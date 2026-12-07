-- DiscussAI Database Initialization
-- Run: docker exec -i discussai-db psql -U discussai -d discussai < scripts/init-db.sql

BEGIN;

CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- Users (NextAuth expects table name "user")
CREATE TABLE IF NOT EXISTS "user" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "name" TEXT,
  "email" TEXT NOT NULL UNIQUE,
  "emailVerified" TIMESTAMP,
  "image" TEXT,
  "apiKey" TEXT,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Accounts (NextAuth expects table name "account")
CREATE TABLE IF NOT EXISTS "account" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "type" VARCHAR(255) NOT NULL,
  "provider" VARCHAR(255) NOT NULL,
  "providerAccountId" VARCHAR(255) NOT NULL,
  "refresh_token" TEXT,
  "access_token" TEXT,
  "expires_at" INTEGER,
  "token_type" VARCHAR(255),
  "scope" TEXT,
  "id_token" TEXT,
  "session_state" TEXT
);

-- Sessions (NextAuth expects table name "session", PK is sessionToken)
CREATE TABLE IF NOT EXISTS "session" (
  "sessionToken" VARCHAR(255) PRIMARY KEY,
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "expires" TIMESTAMP NOT NULL
);

-- Verification Tokens (NextAuth expects table name "verification_token")
CREATE TABLE IF NOT EXISTS "verification_token" (
  "identifier" VARCHAR(255) NOT NULL,
  "token" VARCHAR(255) NOT NULL,
  "expires" TIMESTAMP NOT NULL,
  PRIMARY KEY ("identifier", "token")
);

-- Discussion Sessions (app-specific)
CREATE TABLE IF NOT EXISTS "discussion_sessions" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "title" VARCHAR(500) NOT NULL,
  "sessionType" VARCHAR(20) NOT NULL DEFAULT 'discussion',
  "dialogueMode" VARCHAR(20) NOT NULL,
  "inputMethod" VARCHAR(20) NOT NULL,
  "inputText" TEXT,
  "transcript" JSONB NOT NULL,
  "learningNotes" JSONB NOT NULL,
  "audioUrl" TEXT,
  "ttsVoice" VARCHAR(100),
  "adjustedVersions" JSONB,
  "worksheets" JSONB,
  "accessCode" VARCHAR(8) UNIQUE,
  "sourceSessionId" UUID,
  "charactersCount" INTEGER NOT NULL DEFAULT 0,
  "ttsCostHKD" REAL NOT NULL DEFAULT 0,
  "usedOwnApiKey" BOOLEAN NOT NULL DEFAULT false,
  "creditsUsed" INTEGER,
  "adjustmentsCreditsUsed" INTEGER NOT NULL DEFAULT 0,
  "playbackCreditsUsed" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "practiceCreditsUsed" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "lastAdjustedAt" TIMESTAMP,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Credits
CREATE TABLE IF NOT EXISTS "credits" (
  "userId" UUID PRIMARY KEY REFERENCES "user"("id") ON DELETE CASCADE,
  "balance" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "monthlyBalance" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "monthlyPeriod" VARCHAR(7),
  "updatedAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Credit Transactions
CREATE TABLE IF NOT EXISTS "credit_transactions" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "amount" NUMERIC(12,1) NOT NULL,
  "monthlyAmount" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "monthlyPeriod" VARCHAR(7),
  "type" VARCHAR(30) NOT NULL,
  "description" TEXT,
  "stripeSessionId" TEXT,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Purchases
CREATE TABLE IF NOT EXISTS "purchases" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "stripeSessionId" TEXT NOT NULL UNIQUE,
  "stripePaymentIntentId" TEXT,
  "planName" VARCHAR(20) NOT NULL,
  "creditsAmount" INTEGER NOT NULL,
  "amountHKD" REAL NOT NULL,
  "status" VARCHAR(20) NOT NULL DEFAULT 'pending',
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- Sign-in Logs
CREATE TABLE IF NOT EXISTS "sign_in_logs" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "provider" VARCHAR(50) NOT NULL,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

-- User Sessions (one row per signed-in session; see scripts/migrate-add-user-sessions.sql)
CREATE TABLE IF NOT EXISTS "user_sessions" (
  "id" UUID PRIMARY KEY,
  "userId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW(),
  "expiresAt" TIMESTAMP NOT NULL
);

-- Indexes
CREATE INDEX IF NOT EXISTS "idx_account_userId" ON "account"("userId");
CREATE INDEX IF NOT EXISTS "idx_account_provider" ON "account"("provider", "providerAccountId");
CREATE INDEX IF NOT EXISTS "idx_session_userId" ON "session"("userId");
CREATE INDEX IF NOT EXISTS "idx_discussion_sessions_userId" ON "discussion_sessions"("userId");
CREATE INDEX IF NOT EXISTS "idx_discussion_sessions_createdAt" ON "discussion_sessions"("createdAt" DESC);
CREATE INDEX IF NOT EXISTS "idx_discussion_sessions_accessCode" ON "discussion_sessions"("accessCode") WHERE "accessCode" IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS "idx_discussion_sessions_source" ON "discussion_sessions"("userId", "sourceSessionId") WHERE "sourceSessionId" IS NOT NULL;
CREATE INDEX IF NOT EXISTS "idx_credit_transactions_userId" ON "credit_transactions"("userId");
CREATE INDEX IF NOT EXISTS "idx_credit_transactions_createdAt" ON "credit_transactions"("createdAt" DESC);
CREATE INDEX IF NOT EXISTS "idx_purchases_userId" ON "purchases"("userId");
CREATE INDEX IF NOT EXISTS "idx_purchases_createdAt" ON "purchases"("createdAt" DESC);
CREATE INDEX IF NOT EXISTS "idx_sign_in_logs_userId" ON "sign_in_logs"("userId");
CREATE INDEX IF NOT EXISTS "idx_sign_in_logs_createdAt" ON "sign_in_logs"("createdAt" DESC);
CREATE INDEX IF NOT EXISTS "idx_user_sessions_userId" ON "user_sessions"("userId");

COMMIT;
