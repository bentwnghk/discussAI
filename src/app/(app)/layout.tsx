import { auth } from "@/lib/auth";
import { redirect } from "next/navigation";

export default async function AppLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  const session = await auth();
  // A backstop: the proxy has already turned away requests without a session,
  // so this only catches a session dropped in between. Same destination as the
  // proxy, the landing page, where signing in starts.
  if (!session) redirect("/");
  return <>{children}</>;
}
