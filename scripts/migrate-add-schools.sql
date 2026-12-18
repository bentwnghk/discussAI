-- Schools, classes and user roles: the school/class/user management feature.
-- Run on existing databases that predate it. Safe to run more than once
-- (IF NOT EXISTS everywhere). A fresh install gets the same tables from
-- scripts/init-db.sql, which must be kept in step with this file.
-- Existing users become students; ADMIN_EMAIL users are super-admins whatever
-- the column says (src/lib/db/staff.ts resolves the role at read time).

BEGIN;

-- Schools: email domains place users in a school at sign-in, and
-- "monthlyCredits" is the grant every member receives each month.
CREATE TABLE IF NOT EXISTS "schools" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "name" VARCHAR(200) NOT NULL,
  "domains" TEXT[] NOT NULL DEFAULT '{}'::text[],
  "monthlyCredits" NUMERIC(12,1) NOT NULL DEFAULT 0,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW(),
  "updatedAt" TIMESTAMP NOT NULL DEFAULT NOW()
);

ALTER TABLE "user" ADD COLUMN IF NOT EXISTS "role" VARCHAR(20) NOT NULL DEFAULT 'student';
ALTER TABLE "user" ADD COLUMN IF NOT EXISTS "schoolId" UUID REFERENCES "schools"("id") ON DELETE SET NULL;
ALTER TABLE "user" ADD COLUMN IF NOT EXISTS "schoolManuallyRemoved" BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE "user" ADD COLUMN IF NOT EXISTS "banned" BOOLEAN NOT NULL DEFAULT false;

-- Classes: one school, one teacher. "joinCode" powers the /join/[code] link.
CREATE TABLE IF NOT EXISTS "classes" (
  "id" UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  "schoolId" UUID NOT NULL REFERENCES "schools"("id") ON DELETE CASCADE,
  "name" VARCHAR(100) NOT NULL,
  "form" VARCHAR(50),
  "teacherId" UUID REFERENCES "user"("id") ON DELETE SET NULL,
  "joinCode" VARCHAR(12) NOT NULL,
  "createdAt" TIMESTAMP NOT NULL DEFAULT NOW(),
  CONSTRAINT "classes_joinCode_unique" UNIQUE ("joinCode")
);

-- A student may be in several classes.
CREATE TABLE IF NOT EXISTS "class_members" (
  "classId" UUID NOT NULL REFERENCES "classes"("id") ON DELETE CASCADE,
  "studentId" UUID NOT NULL REFERENCES "user"("id") ON DELETE CASCADE,
  "joinedAt" TIMESTAMP NOT NULL DEFAULT NOW(),
  CONSTRAINT "class_members_classId_studentId_pk" PRIMARY KEY ("classId", "studentId")
);

-- What this month's grant was (src/lib/db/credits.ts tops up a raise mid-month).
ALTER TABLE "credits" ADD COLUMN IF NOT EXISTS "monthlyGrant" NUMERIC(12,1) NOT NULL DEFAULT 0;

CREATE INDEX IF NOT EXISTS "idx_user_schoolId" ON "user"("schoolId");
CREATE INDEX IF NOT EXISTS "idx_classes_schoolId" ON "classes"("schoolId");
CREATE INDEX IF NOT EXISTS "idx_classes_teacherId" ON "classes"("teacherId");
CREATE INDEX IF NOT EXISTS "idx_class_members_studentId" ON "class_members"("studentId");

COMMIT;
