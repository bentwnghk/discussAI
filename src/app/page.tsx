import { redirect } from "next/navigation";
import { Bricolage_Grotesque, Figtree, IBM_Plex_Mono } from "next/font/google";
import { LandingPage } from "@/components/landing/landing-page";
import {
  getAdjustCost,
  getGenerationCost,
  getPracticeCoachCost,
  getResponseCost,
  getWelcomeCredits,
  getWorksheetCost,
} from "@/lib/db/credits";
import { auth } from "@/lib/auth";

// The landing page's type system: display, body and label faces. Loaded here,
// so only this route carries them; the app keeps Inter and Poppins.
const bricolage = Bricolage_Grotesque({
  subsets: ["latin"],
  variable: "--font-bricolage",
  display: "swap",
  preload: false,
});

const figtree = Figtree({
  subsets: ["latin"],
  variable: "--font-figtree",
  display: "swap",
  preload: false,
});

const plexMono = IBM_Plex_Mono({
  subsets: ["latin"],
  weight: ["400", "500", "600"],
  variable: "--font-plex-mono",
  display: "swap",
  preload: false,
});

export default async function HomePage() {
  const session = await auth();
  if (session) redirect("/discuss");

  const welcomeCredits = getWelcomeCredits();
  const generationCost = getGenerationCost();
  const responseCost = getResponseCost();
  const adjustCost = getAdjustCost("discussion");
  const adjustResponseCost = getAdjustCost("response");
  const worksheetCost = getWorksheetCost("discussion");
  const practiceCoachCost = getPracticeCoachCost();

  return (
    <div className={`${bricolage.variable} ${figtree.variable} ${plexMono.variable} font-body`}>
      <LandingPage
        welcomeCredits={welcomeCredits}
        generationCost={generationCost}
        responseCost={responseCost}
        adjustCost={adjustCost}
        adjustResponseCost={adjustResponseCost}
        worksheetCost={worksheetCost}
        practiceCoachCost={practiceCoachCost}
      />
    </div>
  );
}
