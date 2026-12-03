import { readFileSync } from "node:fs";
import path from "node:path";
import { drizzle } from "drizzle-orm/pglite";
import { PGlite } from "@electric-sql/pglite";
import { pgcrypto } from "@electric-sql/pglite/contrib/pgcrypto";
import * as schema from "@/lib/db/schema";

/**
 * A private database for a test file: PGlite, the real PostgreSQL compiled to
 * WebAssembly, so the tests need no server. A test swaps it in for the
 * postgres-js connection like this:
 *
 *   const pg = await vi.hoisted(async () => {
 *     const { createTestDatabase } = await import("@/test/database");
 *     return createTestDatabase();
 *   });
 *   vi.mock("@/lib/db", () => ({ db: pg.db }));
 */
export async function createTestDatabase() {
  const client = new PGlite({ extensions: { pgcrypto } });
  const db = drizzle(client, { schema });
  return { client, db };
}

/** Empties the database and runs scripts/init-db.sql, i.e. a fresh install. */
export async function resetTestDatabase(client: PGlite) {
  await client.exec("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await client.exec(readSql("scripts/init-db.sql"));
}

/** A SQL file of this repository, relative to its root. */
export function readSql(file: string) {
  return readFileSync(path.join(process.cwd(), file), "utf8");
}
