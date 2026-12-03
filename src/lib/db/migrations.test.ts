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
