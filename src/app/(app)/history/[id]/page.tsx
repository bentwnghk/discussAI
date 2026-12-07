import { SessionDetail } from "@/components/history/session-detail";
import { auth } from "@/lib/auth";
import { daysUntil } from "@/lib/audio-ttl";
import { getSessionDetail } from "@/lib/db/discussion-sessions";
import { answersCodeFor } from "@/lib/answers-code";

export default async function SessionDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  // The (app) layout redirects signed-out visitors; guard anyway so a session
  // is never queried without a user.
  const session = await auth();
  const initialSession = session?.user?.id
    ? await getSessionDetail(id, session.user.id)
    : null;

  // Measured against the server clock, which is also what enforces the expiry.
  const expiryDays = initialSession?.audioExpiresAt
    ? daysUntil(initialSession.audioExpiresAt)
    : null;

  // Only the owner of an original sees the code students who kept it need for
  // teacher copies; a kept copy needs one instead of showing it.
  const answersCode =
    initialSession && !initialSession.sourceSessionId ? answersCodeFor(initialSession.id) : null;

  // Keyed by id so moving straight to another session starts from fresh state.
  return (
    <SessionDetail
      key={initialSession?.id ?? id}
      initialSession={initialSession}
      expiryDays={expiryDays}
      answersCode={answersCode}
    />
  );
}
