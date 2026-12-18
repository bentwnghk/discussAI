import { auth } from "@/lib/auth";
import { getClassByJoinCode } from "@/lib/db/classes";
import { JoinClass } from "@/components/join/join-class";
import { Card, CardContent } from "@/components/ui/card";
import { GraduationCap } from "lucide-react";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Join a class",
};

/**
 * A class join link, e.g. /join/AB2CD3EF. Public like /listen: a signed-out
 * visitor signs in right here and comes back to the same link, then joins the
 * class shown. Whether the account may join is the server's call — only the
 * class's school's own domains get in (src/lib/db/classes.ts).
 */
export default async function JoinPage({
  params,
}: {
  params: Promise<{ code: string }>;
}) {
  const { code } = await params;
  const session = await auth();
  const klass = await getClassByJoinCode(code);

  return (
    <div className="container mx-auto px-4 py-12 max-w-md">
      <Card>
        <CardContent className="py-10 px-6 text-center">
          <GraduationCap className="mx-auto h-10 w-10 text-muted-foreground" />
          {klass ? (
            <JoinClass
              code={code}
              signedIn={!!session?.user?.id}
              name={klass.name}
              form={klass.form}
              schoolName={klass.schoolName}
              teacherName={klass.teacherName}
            />
          ) : (
            <div className="mt-4 space-y-1">
              <h1 className="text-xl font-bold font-heading">Class not found</h1>
              <p className="text-sm text-muted-foreground">
                We couldn&apos;t find a class for this link. Ask your teacher for a
                fresh one.
              </p>
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  );
}
