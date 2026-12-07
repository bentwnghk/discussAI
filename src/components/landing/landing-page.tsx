"use client";

import { Fragment, type ComponentType } from "react";
import { signIn } from "next-auth/react";
import { motion, MotionConfig } from "motion/react";
import {
  ArrowRight,
  BookOpen,
  Brain,
  CheckCircle2,
  Coins,
  Download,
  FileSearch,
  FileText,
  Headphones,
  History,
  Layers,
  Lightbulb,
  MessageSquareText,
  PencilLine,
  QrCode,
  Rocket,
  SlidersHorizontal,
  Smartphone,
  Sparkles,
  Speech,
  Sprout,
  Target,
  Upload,
  User,
  Users,
  Volume2,
  Zap,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import {
  AnimatedSection,
  FeatureItem,
  GalaxyBackground,
  GoogleIcon,
  SectionHeading,
  WaveDivider,
  cardVariants,
  glassCard,
  heroItemVariants,
  pillVariants,
  sectionTitleVariants,
  staggerVariants,
} from "@/components/landing/landing-primitives";
import {
  IdeaGrowthCard,
  LevelLadder,
  ListenShowcase,
  ModeToggleMock,
} from "@/components/landing/landing-showcases";

interface LandingPageProps {
  welcomeCredits: number;
  generationCost: number;
  responseCost: number;
  adjustCost: number;
  adjustResponseCost: number;
}

function pluralize(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** How many generations the welcome credits cover; null when the cost is zero. */
function freeCount(credits: number, cost: number) {
  return cost > 0 ? Math.floor(credits / cost) : null;
}

function creditsLine(credits: number, generationCost: number, responseCost: number) {
  const discussions = freeCount(credits, generationCost);
  const responses = freeCount(credits, responseCost);
  if (discussions === null || responses === null) {
    return `${credits} free credits to get you started`;
  }
  return `${credits} free credits — enough for ${pluralize(discussions, "group discussion")} or ${pluralize(responses, "individual response")}`;
}

function costLabel(cost: number, noun: string) {
  return cost > 0 ? `${cost} credits per new ${noun}` : `New ${noun}s are free`;
}

/* ------------------------------------------------------------------ */
/* Hero                                                                */
/* ------------------------------------------------------------------ */

const FLOW = [
  { icon: Sprout, label: "Think it through" },
  { icon: Speech, label: "Hear it discussed" },
  { icon: SlidersHorizontal, label: "Pick your level" },
  { icon: Smartphone, label: "Listen anywhere" },
];

function Hero({
  welcomeCredits,
  generationCost,
  responseCost,
}: Pick<LandingPageProps, "welcomeCredits" | "generationCost" | "responseCost">) {
  return (
    <section className="relative flex min-h-[90vh] flex-col items-center justify-center overflow-hidden bg-gradient-to-b from-[#0f172a] via-[#1e293b] to-[#0f172a]">
      <GalaxyBackground />
      <motion.div
        className="relative z-10 container mx-auto px-4 py-20 text-center"
        variants={staggerVariants(0.12)}
        initial="hidden"
        animate="visible"
      >
        <motion.div variants={heroItemVariants}>
          <div className="mb-6 inline-flex flex-wrap items-center justify-center gap-2 px-5 pt-3 pb-2 text-sm text-white/80 border-t-2 border-emerald-400/60">
            <Sparkles className="h-4 w-4 text-emerald-400" />
            The ultimate HKDSE Paper 4 simulator
            <span className="rounded-full bg-emerald-400/20 px-2 py-0.5 text-xs font-semibold text-emerald-300">
              Now with Guided Thinking
            </span>
          </div>
        </motion.div>

        <motion.h1
          variants={heroItemVariants}
          className="text-6xl sm:text-8xl font-extrabold tracking-tighter text-white"
        >
          Mr.
          <span className="inline-block mx-1">🆖</span>
          <span className="bg-gradient-to-r from-emerald-400 via-teal-400 to-cyan-400 bg-clip-text text-transparent">
            DiscussAI
          </span>
        </motion.h1>

        <motion.p
          variants={heroItemVariants}
          className="mt-3 text-2xl sm:text-3xl font-medium italic text-white/60 bg-gradient-to-r from-emerald-300/80 via-teal-300/80 to-cyan-300/80 bg-clip-text"
        >
          Speak like a 5** — anytime, anywhere.
        </motion.p>

        <motion.p
          variants={heroItemVariants}
          className="mx-auto mt-6 max-w-2xl text-lg leading-relaxed text-white/50"
        >
          Don&apos;t just practice; Simulate. Think it through with Guided
          questions, then hear AI grow your ideas into a realistic four-student
          discussion or a one-minute individual response — for both parts of
          HKDSE Paper 4.
        </motion.p>

        <motion.div
          variants={heroItemVariants}
          className="mx-auto mt-8 flex max-w-4xl flex-wrap items-center justify-center gap-2 sm:gap-3"
        >
          {FLOW.map((step, idx) => (
            <Fragment key={step.label}>
              <div className="flex items-center gap-2 rounded-full border border-white/15 bg-white/[0.08] px-4 py-2 text-sm text-white/85 backdrop-blur-sm">
                <step.icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                {step.label}
              </div>
              {/* Arrows only where the ribbon fits on one line. */}
              {idx < FLOW.length - 1 && (
                <ArrowRight className="hidden h-4 w-4 text-white/30 lg:block" />
              )}
            </Fragment>
          ))}
        </motion.div>

        <motion.div variants={heroItemVariants} className="mt-10">
          <Button
            onClick={() => signIn("google", { callbackUrl: "/discuss" })}
            size="lg"
            className="h-12 px-8 text-base bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-600 hover:to-teal-600 text-white border-0 shadow-lg shadow-emerald-500/25 cursor-pointer"
          >
            <Rocket className="mr-2 h-5 w-5" />
            Get Started Free
          </Button>
        </motion.div>

        <motion.div
          variants={heroItemVariants}
          className="mt-6 inline-flex items-center justify-center gap-2 px-4 py-2 rounded-full bg-white/10 border border-white/20 backdrop-blur-sm text-white/80 text-sm"
        >
          <Coins className="h-4 w-4 text-amber-400" />
          <span>{creditsLine(welcomeCredits, generationCost, responseCost)}</span>
        </motion.div>
      </motion.div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Guided mode                                                         */
/* ------------------------------------------------------------------ */

const GUIDED_STEPS = [
  {
    icon: FileSearch,
    title: "AI reads your paper",
    desc: "Upload a past paper, a photo or a DOCX — or just type a topic. Guided mode picks out the topic, the background and every question prompt.",
  },
  {
    icon: Lightbulb,
    title: "You think, it asks",
    desc: "One question at a time. Stuck? Tap “I'm not sure” for guiding questions that point your thinking without giving the answer away.",
  },
  {
    icon: PencilLine,
    title: "Write in any words you like",
    desc: "English, Chinese or both. Short notes are fine — every idea counts, and there is no wrong answer.",
  },
  {
    icon: Sparkles,
    title: "AI grows your ideas",
    desc: "The candidates agree, build on and politely challenge your points, and the Study Notes show exactly how each idea was developed.",
  },
];

function GuidedSection() {
  return (
    <section className="px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading
          eyebrow="Guided mode"
          badge="New · now the default"
          title="Your ideas first. AI helps you grow them."
          description="Most tools hand you a model answer to memorise. Guided mode makes you think first — just like in the real exam — then builds the discussion around what you wrote."
        />

        <div className="mx-auto grid max-w-6xl items-start gap-10 lg:grid-cols-[1fr_1.1fr]">
          <AnimatedSection className="space-y-5" staggerDelay={0.1}>
            <motion.div variants={cardVariants}>
              <ModeToggleMock />
            </motion.div>
            {GUIDED_STEPS.map(({ icon, title, desc }) => (
              <FeatureItem key={title} icon={icon} title={title}>
                {desc}
              </FeatureItem>
            ))}
            <motion.p
              variants={cardVariants}
              className="rounded-xl border border-dashed px-4 py-3 text-sm leading-relaxed text-muted-foreground"
            >
              Guided thinking is free — credits are only used when you generate.
              Prefer to skip ahead? Quick mode writes the whole discussion straight
              away. Switch any time.
            </motion.p>
          </AnimatedSection>

          <AnimatedSection>
            <motion.div variants={cardVariants}>
              <IdeaGrowthCard />
            </motion.div>
          </AnimatedSection>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Adjust Level                                                        */
/* ------------------------------------------------------------------ */

const ADJUST_POINTS = [
  {
    icon: Layers,
    title: "Everything changes together",
    desc: "Audio, transcript and Study Notes are rewritten as one, so the vocabulary table and strategies always match what you hear.",
  },
  {
    icon: SlidersHorizontal,
    title: "Same ideas, new language",
    desc: "The arguments, speakers and length stay put. Simpler uses everyday words and short sentences; Advanced reaches for richer vocabulary and more complex structures.",
  },
  {
    icon: History,
    title: "Every version is kept",
    desc: "Switch between levels any time in History, export any version to Word, and share all of them through the same access code.",
  },
];

function AdjustSection({
  adjustCost,
  adjustResponseCost,
}: Pick<LandingPageProps, "adjustCost" | "adjustResponseCost">) {
  return (
    <section className="bg-muted/30 px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading
          eyebrow="Adjust Level 調整程度"
          badge="New"
          title="Too hard or too easy? Change the level in one tap."
          description="One tap rewrites the audio, transcript and Study Notes to suit your English level. The ideas, speakers and length stay the same — only the language changes."
        />

        <AnimatedSection className="mx-auto max-w-6xl">
          <LevelLadder />
        </AnimatedSection>

        <AnimatedSection
          className="mx-auto mt-10 grid max-w-5xl gap-6 sm:grid-cols-3"
          staggerDelay={0.1}
        >
          {ADJUST_POINTS.map(({ icon, title, desc }) => (
            <FeatureItem key={title} icon={icon} title={title}>
              {desc}
            </FeatureItem>
          ))}
        </AnimatedSection>

        <p className="mx-auto mt-8 flex max-w-3xl flex-wrap items-center justify-center gap-x-2 gap-y-1 text-center text-xs text-muted-foreground">
          <Coins className="h-3.5 w-3.5 text-amber-500" />
          <span>
            {costLabel(adjustCost, "discussion version")} ·{" "}
            {costLabel(adjustResponseCost, "response version")} · free with your
            own API key
          </span>
        </p>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Listen anywhere                                                     */
/* ------------------------------------------------------------------ */

const LISTEN_POINTS = [
  {
    icon: QrCode,
    title: "A code and a QR for every session",
    desc: "They appear next to the audio in the app and on the Word export — nothing extra to set up.",
  },
  {
    icon: Smartphone,
    title: "Opens on any phone, no sign-in",
    desc: "Scan the QR code or type the six-character code on the Listen page to hear the audio and read the transcript and Study Notes — perfect for the bus, or for sharing with classmates.",
  },
  {
    icon: SlidersHorizontal,
    title: "Levels travel with it",
    desc: "Simpler and Advanced versions you have generated can be switched on the listening page too.",
  },
  {
    icon: Download,
    title: "Take it offline",
    desc: "Download the MP3, or export the Word document with the transcript, Study Notes and QR code.",
  },
];

function ListenSection() {
  return (
    <section className="px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading
          eyebrow="Listen 隨時隨地聽"
          badge="New"
          title="Scan once. Listen anywhere — no sign-in needed."
          description="Every session gets an access code and a QR code, in the app and on the Word export. Scan it on any phone to open a public page with the audio, transcript and Study Notes."
        />

        <div className="mx-auto grid max-w-6xl items-center gap-10 lg:grid-cols-[1.1fr_1fr]">
          <AnimatedSection>
            <motion.div variants={cardVariants}>
              <ListenShowcase />
            </motion.div>
          </AnimatedSection>

          <AnimatedSection className="space-y-6" staggerDelay={0.1}>
            {LISTEN_POINTS.map(({ icon, title, desc }) => (
              <FeatureItem key={title} icon={icon} title={title}>
                {desc}
              </FeatureItem>
            ))}
          </AnimatedSection>
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Features                                                            */
/* ------------------------------------------------------------------ */

const FEATURES = [
  { icon: Users, key: "group", color: "text-emerald-600 dark:text-emerald-400", title: "Group Discussion (Part A)", desc: "Realistic 4-student interactions with authentic voices, turn-taking and strategies modelled after HKDSE Paper 4 Part A." },
  { icon: User, key: "respond", color: "text-cyan-600 dark:text-cyan-400", title: "Individual Response (Part B)", desc: "Practise 1-minute responses to exam-style questions with natural speech, targeted feedback and exam-appropriate language — in your choice of voice." },
  { icon: Upload, key: "upload", color: "text-blue-600 dark:text-blue-400", title: "Snap, Upload, Speak", desc: "Upload images, PDFs or DOCX files — or just type a topic — to generate a custom speaking simulation on the fly." },
  { icon: Zap, key: "depth", color: "text-teal-600 dark:text-teal-400", title: "Normal or Deeper", desc: "Choose a standard discussion, or go Deeper for more ideas and elaboration when you want a challenge." },
  { icon: Volume2, key: "tts", color: "text-sky-600 dark:text-sky-400", title: "Natural Voices", desc: "A distinct AI voice for each candidate with exam-appropriate intonation — and your pick of voice for individual responses." },
  { icon: BookOpen, key: "notes", color: "text-purple-600 dark:text-purple-400", title: "Comprehensive Study Notes", desc: "Ideas 內容要點, Language 語言學習 and Communication Strategies 溝通策略, written in English and Traditional Chinese." },
  { icon: Target, key: "exam", color: "text-rose-600 dark:text-rose-400", title: "Exam-Specific Vocabulary", desc: "Master the exact phrases, discourse markers and expressions that HKDSE examiners look for." },
  { icon: FileText, key: "export", color: "text-amber-600 dark:text-amber-400", title: "Export & History", desc: "Every session is saved with its level versions. Download the MP3 or export a Word document to study offline." },
];

function FeaturesSection() {
  return (
    <section className="bg-muted/30 px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading
          eyebrow="Features"
          title="Everything you need for Paper 4"
          description="Both parts of HKDSE Paper 4 — group discussion and individual response — powered by cutting-edge AI."
        />
        <AnimatedSection className="mx-auto grid max-w-6xl gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {FEATURES.map(({ icon: Icon, key, color, title, desc }) => (
            <motion.div
              key={key}
              variants={cardVariants}
              className={`rounded-2xl p-5 ${glassCard} group hover:scale-[1.02] transition-transform duration-300`}
            >
              <div className={`mb-3 rounded-xl bg-white/10 p-2.5 inline-block ${color}`}>
                <Icon className="h-5 w-5" />
              </div>
              <h3 className="font-semibold text-base mb-1">{title}</h3>
              <p className="text-sm text-muted-foreground leading-relaxed">{desc}</p>
            </motion.div>
          ))}
        </AnimatedSection>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* How it works                                                        */
/* ------------------------------------------------------------------ */

interface JourneyStep {
  icon: ComponentType<{ className?: string }>;
  label: string;
}

const DISCUSSION_JOURNEY: JourneyStep[] = [
  { icon: Upload, label: "Upload the exam paper or type a topic" },
  { icon: Lightbulb, label: "Think it through with Guided questions" },
  { icon: Brain, label: "AI builds a 4-student discussion around your ideas" },
  { icon: SlidersHorizontal, label: "Adjust the level — Simpler or Advanced" },
  { icon: Headphones, label: "Listen, read the transcript & Study Notes" },
  { icon: FileText, label: "Export to Word or listen on your phone" },
];

const RESPONSE_JOURNEY: JourneyStep[] = [
  { icon: Upload, label: "Upload the paper or type a question" },
  { icon: MessageSquareText, label: "AI extracts the Part B questions for you to pick" },
  { icon: Lightbulb, label: "Think it through with Guided questions" },
  { icon: Brain, label: "AI builds your 1-minute response around your ideas" },
  { icon: SlidersHorizontal, label: "Adjust the level — Simpler or Advanced" },
  { icon: Headphones, label: "Listen, review the Study Notes & export" },
];

function JourneyColumn({
  icon: Icon,
  title,
  iconClass,
  activeBadge,
  steps,
}: {
  icon: ComponentType<{ className?: string }>;
  title: string;
  iconClass: string;
  activeBadge: string;
  steps: JourneyStep[];
}) {
  return (
    <div>
      <div className="mb-6 flex items-center gap-2">
        <div className={cn("rounded-lg p-2", iconClass)}>
          <Icon className="h-5 w-5" />
        </div>
        <h3 className="text-lg font-bold">{title}</h3>
      </div>
      <AnimatedSection staggerDelay={0.08}>
        {steps.map(({ icon: StepIcon, label }, idx) => (
          <motion.div
            key={label}
            variants={cardVariants}
            className="relative flex items-center gap-4"
          >
            <div className="relative flex flex-col items-center">
              <div
                className={cn(
                  "flex items-center justify-center w-9 h-9 rounded-full text-xs font-bold text-white shrink-0",
                  idx === 0 ? activeBadge : "bg-gradient-to-br from-slate-500 to-slate-600"
                )}
              >
                {String(idx + 1).padStart(2, "0")}
              </div>
              {idx < steps.length - 1 && (
                <div className="w-0.5 h-10 bg-gradient-to-b from-border to-transparent" />
              )}
            </div>
            <div className={cn("flex items-center gap-3", idx < steps.length - 1 && "pb-10")}>
              <div className="p-1.5 rounded-lg bg-muted">
                <StepIcon className="h-3.5 w-3.5 text-muted-foreground" />
              </div>
              <span className="font-medium text-sm">{label}</span>
            </div>
          </motion.div>
        ))}
      </AnimatedSection>
    </div>
  );
}

function JourneySection() {
  return (
    <section className="px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading
          eyebrow="How It Works"
          title="Your Paper 4 Journey"
          description="The same rhythm for both parts of the exam — think, listen, adjust, then take it with you."
        />
        <div className="grid gap-8 sm:grid-cols-2 max-w-5xl mx-auto">
          <JourneyColumn
            icon={Users}
            title="Part A: Group Discussion"
            iconClass="bg-emerald-100 dark:bg-emerald-900/30"
            activeBadge="bg-gradient-to-br from-emerald-500 to-teal-500"
            steps={DISCUSSION_JOURNEY}
          />
          <JourneyColumn
            icon={User}
            title="Part B: Individual Response"
            iconClass="bg-cyan-100 dark:bg-cyan-900/30"
            activeBadge="bg-gradient-to-br from-cyan-500 to-blue-500"
            steps={RESPONSE_JOURNEY}
          />
        </div>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Skills                                                              */
/* ------------------------------------------------------------------ */

const SKILLS = [
  "Developing Your Own Ideas",
  "Agreeing & Disagreeing",
  "Turn-Taking",
  "Clarification",
  "Elaboration",
  "Giving Examples",
  "Summarizing",
  "Persuasion",
  "Active Listening",
  "Discourse Markers",
  "Expressing Opinions",
  "Giving Justifications",
  "Time Management",
  "Organizing Ideas",
];

function SkillsSection() {
  return (
    <section className="bg-muted/30 px-4 py-20">
      <div className="container mx-auto">
        <SectionHeading eyebrow="Skills" title={"Skills You'll Master"} />
        <AnimatedSection className="flex flex-wrap justify-center gap-3 max-w-3xl mx-auto">
          {SKILLS.map((skill) => (
            <motion.span
              key={skill}
              variants={pillVariants}
              className="inline-flex items-center gap-1.5 px-4 py-2 rounded-full text-sm font-medium bg-white/60 dark:bg-white/10 border border-white/30 dark:border-white/10 backdrop-blur-sm"
            >
              <CheckCircle2 className="h-3.5 w-3.5 text-emerald-500" />
              {skill}
            </motion.span>
          ))}
        </AnimatedSection>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Final CTA                                                           */
/* ------------------------------------------------------------------ */

function FinalCta() {
  return (
    <section className="relative py-24 px-4 overflow-hidden bg-gradient-to-b from-[#0f172a] via-[#1e293b] to-[#0f172a]">
      <GalaxyBackground />
      <div className="relative z-10 container mx-auto text-center">
        <AnimatedSection>
          <motion.h2
            variants={sectionTitleVariants}
            className="text-4xl sm:text-6xl font-extrabold tracking-tight text-white mb-4"
          >
            Ready to speak like a 5**?
          </motion.h2>
          <motion.p
            variants={sectionTitleVariants}
            className="text-white/50 mb-8 max-w-xl mx-auto"
          >
            Think it through, hear it discussed, adjust the level, and take it
            with you — for both parts of HKDSE Paper 4.
          </motion.p>
          <motion.div variants={heroItemVariants}>
            <Button
              onClick={() => signIn("google", { callbackUrl: "/discuss" })}
              size="lg"
              className="h-12 px-8 text-base bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-600 hover:to-teal-600 text-white border-0 shadow-lg shadow-emerald-500/25 cursor-pointer"
            >
              <GoogleIcon />
              Sign in with Google
              <ArrowRight className="ml-2 h-4 w-4" />
            </Button>
          </motion.div>
        </AnimatedSection>
      </div>
    </section>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                                */
/* ------------------------------------------------------------------ */

export function LandingPage({
  welcomeCredits,
  generationCost,
  responseCost,
  adjustCost,
  adjustResponseCost,
}: LandingPageProps) {
  return (
    <MotionConfig reducedMotion="user">
      <div className="relative">
        <Hero
          welcomeCredits={welcomeCredits}
          generationCost={generationCost}
          responseCost={responseCost}
        />
        <WaveDivider />
        <GuidedSection />
        <AdjustSection adjustCost={adjustCost} adjustResponseCost={adjustResponseCost} />
        <ListenSection />
        <FeaturesSection />
        <JourneySection />
        <SkillsSection />
        <FinalCta />
      </div>
    </MotionConfig>
  );
}
