import { NextRequest, NextResponse } from "next/server";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions, users } from "@/lib/db/schema";
import { desc, asc, sql, ilike, or, and, eq, type SQL } from "drizzle-orm";
import { getGenerationCost, getResponseCost } from "@/lib/db/credits";
import {
  canAccessClass,
  getStaffContext,
  sessionScope,
  type StaffContext,
} from "@/lib/db/staff";

/**
 * The Usage tab's rows, scoped to the caller: a super-admin sees everything,
 * an admin their school, a teacher their own classes' students. Teachers are
 * sent no credit or cost figures at all — the numbers never leave the server.
 */
export async function GET(req: NextRequest) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }
    const viewer: StaffContext = await getStaffContext(session.user.id);
    if (viewer.role === "student") {
      return NextResponse.json({ error: "Forbidden" }, { status: 403 });
    }
    const showCosts = viewer.role !== "teacher";

    const { searchParams } = new URL(req.url);
    const sortBy = searchParams.get("sortBy") || "createdAt";
    const sortOrder = searchParams.get("sortOrder") || "desc";
    const search = searchParams.get("q") || "";
    const classId = searchParams.get("classId") || "";
    const audience = searchParams.get("audience") || "";
    const schoolId = searchParams.get("schoolId") || "";

    const conditions: SQL[] = [];
    const scope = sessionScope(viewer);
    if (scope) conditions.push(scope);

    if (classId) {
      // The class must be in the caller's scope, then so must its students.
      if (!(await canAccessClass(viewer, classId))) {
        return NextResponse.json({ error: "Forbidden" }, { status: 403 });
      }
      conditions.push(sql`EXISTS (
        SELECT 1 FROM "class_members" cm
        WHERE cm."classId" = ${classId} AND cm."studentId" = ${discussionSessions.userId}
      )`);
    }
    if (audience === "students" || audience === "teachers") {
      conditions.push(eq(users.role, audience === "students" ? "student" : "teacher"));
    }
    if (schoolId && viewer.role === "super-admin") {
      conditions.push(eq(users.schoolId, schoolId));
    }

    if (search.trim()) {
      const term = `%${search.trim()}%`;
      const searchCondition = or(
        ilike(users.name, term),
        ilike(users.email, term),
        ilike(discussionSessions.title, term),
        ilike(discussionSessions.dialogueMode, term)
      );
      if (searchCondition) conditions.push(searchCondition);
    }

    const orderColumn =
      sortBy === "userName"
        ? users.name
        : sortBy === "title"
          ? discussionSessions.title
          : sortBy === "dialogueMode"
            ? discussionSessions.dialogueMode
            : discussionSessions.createdAt;
    const orderFn = sortOrder === "asc" ? asc : desc;

    const rows = await db
      .select({
        id: discussionSessions.id,
        userName: users.name,
        email: users.email,
        title: discussionSessions.title,
        sessionType: discussionSessions.sessionType,
        dialogueMode: discussionSessions.dialogueMode,
        createdAt: discussionSessions.createdAt,
        usedOwnApiKey: discussionSessions.usedOwnApiKey,
        ttsCostHKD: discussionSessions.ttsCostHKD,
        creditsUsed: discussionSessions.creditsUsed,
        adjustmentsCreditsUsed: discussionSessions.adjustmentsCreditsUsed,
        playbackCreditsUsed: discussionSessions.playbackCreditsUsed,
        practiceCreditsUsed: discussionSessions.practiceCreditsUsed,
        lastAdjustedAt: discussionSessions.lastAdjustedAt,
        classList: sql<string>`COALESCE((
          SELECT string_agg(c.name, ', ' ORDER BY cm."joinedAt")
          FROM "class_members" cm
          JOIN "classes" c ON c."id" = cm."classId"
          WHERE cm."studentId" = ${users.id}
        ), '')`,
      })
      .from(discussionSessions)
      .innerJoin(users, sql`${discussionSessions.userId} = ${users.id}`)
      .where(conditions.length > 0 ? and(...conditions) : undefined)
      .orderBy(orderFn(orderColumn));

    // Teachers get the rows without the money: the fields are dropped here,
    // so a figure can only reach an admin or super-admin.
    const discussions = rows.map((row) =>
      showCosts
        ? row
        : {
            id: row.id,
            userName: row.userName,
            email: row.email,
            title: row.title,
            sessionType: row.sessionType,
            dialogueMode: row.dialogueMode,
            createdAt: row.createdAt,
            lastAdjustedAt: row.lastAdjustedAt,
            classList: row.classList,
          }
    );

    return NextResponse.json({
      discussions,
      showCosts,
      generationCost: showCosts ? getGenerationCost() : undefined,
      responseCost: showCosts ? getResponseCost() : undefined,
    });
  } catch (error) {
    console.error("Admin discussions GET error:", error);
    return NextResponse.json(
      { error: "Failed to fetch discussions." },
      { status: 500 }
    );
  }
}
