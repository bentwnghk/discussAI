import { LandingPage } from "@/components/landing/landing-page";
import { auth } from "@/lib/auth";
import { redirect } from "next/navigation";
import {
  getAdjustCost,
  getGenerationCost,
  getResponseCost,
  getWelcomeCredits,
} from "@/lib/db/credits";

export default async function HomePage() {
  const session = await auth();
  if (session) redirect("/discuss");

  const welcomeCredits = getWelcomeCredits();
  const generationCost = getGenerationCost();
  const responseCost = getResponseCost();
  const adjustCost = getAdjustCost("discussion");
  const adjustResponseCost = getAdjustCost("response");

  return (
    <LandingPage
      welcomeCredits={welcomeCredits}
      generationCost={generationCost}
      responseCost={responseCost}
      adjustCost={adjustCost}
      adjustResponseCost={adjustResponseCost}
    />
  );
}
