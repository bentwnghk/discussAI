import { auth } from "@/lib/auth";
import { getUserRole } from "@/lib/db/staff";
import { redirect } from "next/navigation";

export default async function AdminLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const session = await auth();
  // The proxy has already turned away requests without a session; this is the
  // role half of the guard: only staff reach the dashboard. The role is read
  // from the database, so a demotion applies at once.
  if (!session?.user?.id) redirect("/discuss");
  if ((await getUserRole(session.user.id)) === "student") redirect("/discuss");
  return <>{children}</>;
}
