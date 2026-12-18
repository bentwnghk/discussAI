import { PGlite } from "@electric-sql/pglite";
import { pgcrypto } from "@electric-sql/pglite/contrib/pgcrypto";
import { describe, expect, test } from "vitest";
import { readSql } from "@/test/database";
/**
 * scripts/init-db.sql (a fresh install), the SQL migration (an existing install)
 * and the Drizzle migration (npm run db:migrate) must each leave the same table
 * behind. PostgreSQL names constraints itself in the first two, Drizzle names
 * them, and only the hand-written SQL carries indexes: the repo's convention.
 */
describe("user_sessions", () => {
  const initDb = readSql("scripts/init-db.sql");

  // The init script as it was before the table existed.
  const oldInitDb = initDb
    .replace(/-- User Sessions[\s\S]*?\);\n\n/, "")
    .replace(/^CREATE INDEX IF NOT EXISTS "idx_user_sessions_userId".*\n/m, "");

  async function install(...scripts: string[]) {
    const db = new PGlite({ extensions: { pgcrypto } });
    for (const sql of scripts) await db.exec(sql);
    const columns = (
      await db.query<{ column_name: string; data_type: string; is_nullable: string; column_default: string | null }>(
        `SELECT column_name, data_type, is_nullable, column_default
           FROM information_schema.columns WHERE table_name = 'user_sessions'
          ORDER BY ordinal_position`
      )
    ).rows;
    const constraints = (
      await db.query<{ contype: string; def: string }>(
        `SELECT contype, pg_get_constraintdef(oid) AS def
           FROM pg_constraint WHERE conrelid = 'user_sessions'::regclass
          ORDER BY contype, def`
      )
    ).rows;
    const indexes = (
      await db.query<{ indexname: string }>(
        `SELECT indexname FROM pg_indexes WHERE tablename = 'user_sessions' ORDER BY indexname`
      )
    ).rows.map((row) => row.indexname);
    await db.close();
    return { columns, constraints, indexes };
  }

  test("is created the same way by a fresh install, the SQL migration and the Drizzle migration", async () => {
    expect(oldInitDb).not.toContain("user_sessions");

    const fresh = await install(initDb);
    const migrated = await install(oldInitDb, readSql("scripts/migrate-add-user-sessions.sql"));
    const drizzled = await install(
      oldInitDb,
      readSql("src/lib/db/migrations/0009_wooden_baron_zemo.sql")
    );

    expect(fresh.columns.map((column) => column.column_name)).toEqual([
      "id",
      "userId",
      "createdAt",
      "expiresAt",
    ]);
    expect(migrated.columns).toEqual(fresh.columns);
    expect(drizzled.columns).toEqual(fresh.columns);
    expect(migrated.constraints).toEqual(fresh.constraints);
    expect(drizzled.constraints).toEqual(fresh.constraints);

    expect(migrated.indexes).toEqual(fresh.indexes);
    expect(fresh.indexes).toEqual(["idx_user_sessions_userId", "user_sessions_pkey"]);
    expect(drizzled.indexes).toEqual(["user_sessions_pkey"]);
  });
});

describe("schools, classes and roles", () => {
  const initDb = readSql("scripts/init-db.sql");

  // The init script as it was before schools existed: everything this feature
  // added sits between SECTION markers, so stripping them winds it back.
  const oldInitDb = initDb.replace(
    /-- SECTION [\w-]+:start[\s\S]*?-- SECTION [\w-]+:end\n/g,
    ""
  );

  interface Shape {
    columns: { column_name: string; data_type: string; is_nullable: string; column_default: string | null }[];
    constraints: { contype: string; def: string }[];
    indexes: string[];
  }

  async function install(...scripts: string[]): Promise<Record<string, Shape>> {
    const db = new PGlite({ extensions: { pgcrypto } });
    for (const sql of scripts) await db.exec(sql);
    const tables = ["schools", "classes", "class_members"];
    const shapes: Record<string, Shape> = {};
    for (const table of tables) {
      shapes[table] = {
        columns: (
          await db.query<{ column_name: string; data_type: string; is_nullable: string; column_default: string | null }>(
            `SELECT column_name, data_type, is_nullable, column_default
               FROM information_schema.columns WHERE table_name = $1
              ORDER BY ordinal_position`,
            [table]
          )
        ).rows,
        constraints: (
          await db.query<{ contype: string; def: string }>(
            `SELECT contype, pg_get_constraintdef(oid) AS def
               FROM pg_constraint WHERE conrelid = $1::regclass
              ORDER BY contype, def`,
            [table]
          )
        ).rows,
        indexes: (
          await db.query<{ indexname: string }>(
            `SELECT indexname FROM pg_indexes WHERE tablename = $1 ORDER BY indexname`,
            [table]
          )
        ).rows.map((row) => row.indexname),
      };
    }
    await db.close();
    return shapes;
  }

  /** Columns of one table as a sorted set: the migration appends them at the end. */
  const columnSet = (shape: Shape) =>
    shape.columns
      .map((c) => `${c.column_name} ${c.data_type} ${c.is_nullable} ${c.column_default}`)
      .sort();

  test("stripping the sections removes the feature from the init script", () => {
    for (const word of ["schools", "classes", "class_members", "monthlyGrant", "joinCode", "schoolManuallyRemoved"]) {
      expect(oldInitDb).not.toContain(word);
    }
  });

  test("the feature tables are created the same way by a fresh install, the SQL migration and the Drizzle migration", async () => {
    const fresh = await install(initDb);
    const migrated = await install(oldInitDb, readSql("scripts/migrate-add-schools.sql"));
    const drizzled = await install(
      oldInitDb,
      readSql("src/lib/db/migrations/0013_purple_sunset_bain.sql")
    );

    for (const table of ["schools", "classes", "class_members"]) {
      expect(columnSet(migrated[table])).toEqual(columnSet(fresh[table]));
      expect(columnSet(drizzled[table])).toEqual(columnSet(fresh[table]));
      expect(migrated[table].constraints).toEqual(fresh[table].constraints);
      expect(drizzled[table].constraints).toEqual(fresh[table].constraints);
      // The hand-written SQL carries the indexes (the repo's convention); the
      // Drizzle migration does not.
      expect(migrated[table].indexes).toEqual(fresh[table].indexes);
    }
    // The join code's unique constraint indexes `classes` on all three paths;
    // the Drizzle migration adds none of the hand-written lookups.
    expect(fresh.classes.indexes).toEqual([
      "classes_joinCode_unique",
      "classes_pkey",
      "idx_classes_schoolId",
      "idx_classes_teacherId",
    ]);
    expect(drizzled.classes.indexes).toEqual(["classes_joinCode_unique", "classes_pkey"]);
    expect(fresh.schools.indexes).toEqual(["schools_pkey"]);
    expect(fresh.class_members.indexes).toEqual([
      "class_members_classId_studentId_pk",
      "idx_class_members_studentId",
    ]);  });

  test("the new columns on user and credits match across all three paths", async () => {
    const db = new PGlite({ extensions: { pgcrypto } });
    const readColumns = async (scripts: string[]) => {
      await db.exec("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
      for (const sql of scripts) await db.exec(sql);
      const rows = (
        await db.query<{ column_name: string; data_type: string; is_nullable: string; column_default: string | null }>(
          `SELECT table_name, column_name, data_type, is_nullable, column_default
             FROM information_schema.columns
            WHERE (table_name = 'user' AND column_name IN ('role', 'schoolId', 'schoolManuallyRemoved', 'banned'))
               OR (table_name = 'credits' AND column_name = 'monthlyGrant')
            ORDER BY table_name, column_name`
        )
      ).rows;
      return rows;
    };

    try {
      const fresh = await readColumns([initDb]);
      const migrated = await readColumns([oldInitDb, readSql("scripts/migrate-add-schools.sql")]);
      const drizzled = await readColumns([
        oldInitDb,
        readSql("src/lib/db/migrations/0013_purple_sunset_bain.sql"),
      ]);
      expect(migrated).toEqual(fresh);
      expect(drizzled).toEqual(fresh);
      expect(fresh.map((r) => r.column_name)).toEqual([
        "monthlyGrant",
        "banned",
        "role",
        "schoolId",
        "schoolManuallyRemoved",
      ]);
    } finally {
      await db.close();
    }
  });
});
