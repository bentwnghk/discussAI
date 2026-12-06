import { notFound } from "next/navigation";
import { PracticeGame } from "@/components/practice/practice-game";
import { auth } from "@/lib/auth";
import { getPracticeData } from "@/lib/worksheet/practice-data";
import type { ContentLevel } from "@/types";

const LEVELS: ContentLevel[] = ["original", "simpler", "advanced"];

export default async function PracticePage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<{ level?: string }>;
}) {
  const { id } = await params;
  const { level: requested } = await searchParams;
  const level = LEVELS.find((value) => value === requested) ?? "original";

  const session = await auth();
  const data = session?.user?.id ? await getPracticeData(id, session.user.id, level) : null;
  if (!data) notFound();

  return <PracticeGame key={`${data.sessionId}:${data.level}`} data={data} />;
}
