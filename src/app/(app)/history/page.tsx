import { HistoryList } from "@/components/history/history-list";
import { auth } from "@/lib/auth";
import { getGenerationCost, getResponseCost } from "@/lib/db/credits";
import { listSessionSummaries } from "@/lib/db/discussion-sessions";

export default async function HistoryPage() {
  // The (app) layout redirects signed-out visitors; guard anyway so the
  // list is never queried without a user.
  const session = await auth();
  const initialItems = session?.user?.id
    ? await listSessionSummaries(session.user.id)
    : [];

  return (
    <HistoryList
      initialItems={initialItems}
      generationCost={getGenerationCost()}
      responseCost={getResponseCost()}
    />
  );
}
