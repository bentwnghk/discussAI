import { redirect } from "next/navigation";
import { auth } from "@/lib/auth";
import { getStaffContext } from "@/lib/db/staff";
import { Dashboard } from "@/components/admin/dashboard";

export const metadata = { title: "Dashboard" };

/**
 * The staff dashboard. The role comes from the database, and a student is
 * sent back to the app: only super-admins, admins and teachers land here, and
 * the dashboard shows each a different set of tabs.
 */
export default async function AdminPage() {
  const session = await auth();
  if (!session?.user?.id) redirect("/discuss");

  const viewer = await getStaffContext(session.user.id);
  if (viewer.role === "student") redirect("/discuss");

  return <Dashboard viewer={viewer} />;
}
