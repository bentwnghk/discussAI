import { NextRequest, NextResponse } from "next/server";
import { and, eq, sql } from "drizzle-orm";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";
import { discussionSessions } from "@/lib/db/schema";
import { saveAdjustedVersionSchema } from "@/lib/ai/schemas";
import { normalizeLearningNotes } from "@/lib/ai/notes-formatter";
import type { AdjustedVersion, AdjustedVersions } from "@/types";

export async function POST(
  req: NextRequest,
  { params }: { params: Promise<{ id: string }> }
) {
  try {
    const session = await auth();
    if (!session?.user?.id) {
      return NextResponse.json({ error: "Unauthorized" }, { status: 401 });
    }

    const parsed = saveAdjustedVersionSchema.safeParse(await req.json().catch(() => null));
    if (!parsed.success) {
      return NextResponse.json({ error: "Invalid request." }, { status: 400 });
    }

    const { id } = await params;
    const [existing] = await db
      .select({ adjustedVersions: discussionSessions.adjustedVersions })
      .from(discussionSessions)
      .where(
        and(
          eq(discussionSessions.id, id),
          eq(discussionSessions.userId, session.user.id)
        )
      );

    if (!existing) {
      return NextResponse.json({ error: "Not found." }, { status: 404 });
    }

    const version: AdjustedVersion = {
      level: parsed.data.level,
      transcript: parsed.data.transcript,
      learningNotes: normalizeLearningNotes(parsed.data.learningNotes),
      audioUrl: parsed.data.audioUrl,
      charactersCount: parsed.data.charactersCount,
      createdAt: new Date().toISOString(),
    };

    const adjustedVersions: AdjustedVersions = {
      ...((existing.adjustedVersions as AdjustedVersions | null) ?? {}),
      [version.level]: version,
    };

    // Accumulate the credits consumed by this adjustment generation so the
    // session's total cost reflects the original generation plus every
    // adjusted version (creditsUsed stays as the original generation's cost).
    const adjustmentCredits =
      parsed.data.creditsUsed === undefined
        ? 0
        : Math.max(0, Math.trunc(parsed.data.creditsUsed));

    const [updated] = await db
      .update(discussionSessions)
      .set({
        adjustedVersions,
        adjustmentsCreditsUsed: sql`${discussionSessions.adjustmentsCreditsUsed} + ${adjustmentCredits}`,
        lastAdjustedAt: new Date(),
      })
      .where(
        and(
          eq(discussionSessions.id, id),
          eq(discussionSessions.userId, session.user.id)
        )
      )
      .returning({
        adjustmentsCreditsUsed: discussionSessions.adjustmentsCreditsUsed,
        lastAdjustedAt: discussionSessions.lastAdjustedAt,
      });

    return NextResponse.json({
      adjustedVersions,
      adjustmentsCreditsUsed: updated?.adjustmentsCreditsUsed ?? 0,
      lastAdjustedAt: (updated?.lastAdjustedAt ?? new Date()).toISOString(),
    });
  } catch (error) {
    console.error("History adjusted POST error:", error);
    return NextResponse.json(
      { error: "Failed to save adjusted version." },
      { status: 500 }
    );
  }
}
