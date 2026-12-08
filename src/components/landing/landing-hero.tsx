"use client";

import type { ReactNode } from "react";
import { motion, type Variants } from "motion/react";
import { ArrowRight, Coins } from "lucide-react";
import { cn } from "@/lib/utils";
import {
  Eyebrow,
  GoogleIcon,
  ScaledFrame,
  SignInButton,
  Tile,
  container,
  heroItemVariants,
  staggerVariants,
  tileVariants,
} from "@/components/landing/landing-primitives";
import { IdeaNote, TranscriptCard } from "@/components/landing/landing-showcases";
import { PhoneGame, WorksheetPaper } from "@/components/landing/landing-practice-mocks";
import { KEY_TURN } from "@/components/landing/landing-sample";

/* ------------------------------------------------------------------ */
/* Copy                                                                */
/* ------------------------------------------------------------------ */

function pluralize(count: number, noun: string) {
  return `${count} ${noun}${count === 1 ? "" : "s"}`;
}

/** How many of something the welcome credits cover; null when it costs nothing. */
function freeCount(credits: number, cost: number) {
  return cost > 0 ? Math.floor(credits / cost) : null;
}

export function creditsLine(credits: number, costs: { discussion: number; response: number; worksheet: number }) {
  const discussions = freeCount(credits, costs.discussion);
  const responses = freeCount(credits, costs.response);
  const worksheets = freeCount(credits, costs.worksheet);
  if (discussions === null || responses === null || worksheets === null) {
    return `${credits} free credits to get you started`;
  }
  return `${credits} free credits — ${pluralize(discussions, "discussion")}, ${pluralize(responses, "response")} or ${pluralize(worksheets, "worksheet")}`;
}

/** Three words of it, set down as Sentence Builder hands out its tiles. */
const HEADLINE: string[][] = [
  ["Think", "it."],
  ["Hear", "it."],
  ["Practise", "it."],
];

/* ------------------------------------------------------------------ */
/* The composite: one discussion, three ways                           */
/* ------------------------------------------------------------------ */

/** A numbered stop on the way from an idea to a game. */
function StopChip({ step, label, last = false, className }: { step: number; label: string; last?: boolean; className?: string }) {
  return (
    <span
      className={cn(
        "absolute z-20 inline-flex items-center gap-1.5 rounded-md bg-ink px-2 py-1 font-label text-[11px] font-medium tracking-[0.1em] whitespace-nowrap text-chalk uppercase shadow-[0_8px_18px_rgb(8_16_32/0.5)] ring-1 ring-white/20",
        className
      )}
    >
      <span className="text-gold">{step}</span>
      {label}
      {!last && <ArrowRight className="size-3 text-chalk/60" />}
    </span>
  );
}

const settle: Variants = {
  hidden: { opacity: 0, y: 40, scale: 0.94 },
  visible: ({ rotate, delay }: { rotate: number; delay: number }) => ({
    opacity: 1,
    y: 0,
    scale: 1,
    rotate,
    transition: { delay, duration: 0.8, ease: [0.22, 1, 0.36, 1] },
  }),
};

/** One artifact of the workflow, laid on the canvas and settling into place. */
function Layer({
  x,
  y,
  z,
  rotate = 0,
  delay,
  className,
  children,
}: {
  x: number;
  y: number;
  z: number;
  rotate?: number;
  delay: number;
  className?: string;
  children: ReactNode;
}) {
  return (
    <motion.div
      className={cn("absolute", className)}
      style={{ left: x, top: y, zIndex: z }}
      custom={{ rotate, delay }}
      variants={settle}
      initial="hidden"
      animate="visible"
    >
      {children}
    </motion.div>
  );
}

const COMPOSITE_LABEL =
  "A student's own note grows into a four-candidate discussion, becomes a printed worksheet with words blanked out, and is rebuilt as a word-tile game on a phone.";

/** The whole workflow at a glance: the idea, the discussion, the worksheet, the game. 640 × 760 before scaling. */
export function HeroComposite({ className }: { className?: string }) {
  return (
    <ScaledFrame width={640} height={760} className={className}>
      <div role="img" aria-label={COMPOSITE_LABEL}>
        <div aria-hidden className="relative h-full w-full">
          {/* The worksheet lies under the others, as paper does. */}
          <Layer x={290} y={0} z={1} rotate={2.5} delay={1.05}>
            <StopChip step={3} label="Your worksheet" className="-top-3 -left-4" />
            <ScaledFrame width={600} height={848} scale={0.43}>
              <WorksheetPaper page="blanks" />
            </ScaledFrame>
          </Layer>

          <Layer x={0} y={20} z={2} rotate={-3.5} delay={0.55}>
            <StopChip step={1} label="Your idea" className="-top-3 -left-2" />
            <IdeaNote compact className="w-[262px]" />
          </Layer>

          <Layer x={0} y={290} z={3} rotate={-1} delay={0.8}>
            <StopChip step={2} label="The discussion" className="-top-3 left-3" />
            <TranscriptCard turns={[KEY_TURN, 3]} className="w-[306px]" />
          </Layer>

          {/* Over the later rows of the worksheet only: its third turn, the one followed, stays in view. */}
          <Layer x={430} y={300} z={4} rotate={1.5} delay={1.3}>
            <StopChip step={4} label="Play it online" last className="top-5 -left-[132px]" />
            <ScaledFrame width={412} height={880} scale={0.5}>
              <PhoneGame game="scramble" />
            </ScaledFrame>
          </Layer>
        </div>
      </div>
    </ScaledFrame>
  );
}

/** The same for a phone's width: the discussion, the worksheet and the game. 420 × 480 before scaling. */
export function HeroCompositeSmall({ className }: { className?: string }) {
  return (
    <ScaledFrame width={420} height={480} className={className}>
      <div role="img" aria-label={COMPOSITE_LABEL}>
        <div aria-hidden className="relative h-full w-full">
          <Layer x={196} y={0} z={1} rotate={2.5} delay={0.55}>
            <StopChip step={3} label="Your worksheet" className="-top-3 -left-4" />
            <ScaledFrame width={600} height={848} scale={0.3}>
              <WorksheetPaper page="blanks" />
            </ScaledFrame>
          </Layer>
          <Layer x={0} y={40} z={2} rotate={-2.5} delay={0.4}>
            <StopChip step={2} label="The discussion" className="-top-3 -left-2" />
            <TranscriptCard turns={[KEY_TURN]} className="w-[226px]" />
          </Layer>
          <Layer x={226} y={60} z={3} rotate={1.5} delay={0.7}>
            <StopChip step={4} label="Play it online" last className="top-4 -left-[104px]" />
            <ScaledFrame width={412} height={880} scale={0.46}>
              <PhoneGame game="scramble" />
            </ScaledFrame>
          </Layer>
        </div>
      </div>
    </ScaledFrame>
  );
}

/* ------------------------------------------------------------------ */
/* Hero                                                                */
/* ------------------------------------------------------------------ */

interface HeroProps {
  welcomeCredits: number;
  generationCost: number;
  responseCost: number;
  worksheetCost: number;
}

/** The headline itself holds back, then lets its tiles drop in one after another. */
const headlineVariants: Variants = {
  hidden: { opacity: 0 },
  visible: { opacity: 1, transition: { staggerChildren: 0.11, delayChildren: 0.12 } },
};

export function Hero({ welcomeCredits, generationCost, responseCost, worksheetCost }: HeroProps) {
  return (
    <section className="relative isolate overflow-hidden bg-ink text-chalk">
      {/* Ruled lines, faint as they would be on writing paper. */}
      <div
        aria-hidden
        className="pointer-events-none absolute inset-0 -z-10 bg-[repeating-linear-gradient(to_bottom,transparent_0,transparent_35px,rgb(244_245_241/0.045)_35px,rgb(244_245_241/0.045)_36px)]"
      />
      <div className={cn(container, "grid items-center gap-12 py-14 sm:py-20 lg:grid-cols-12 lg:gap-10 lg:py-20")}>
        <motion.div className="min-w-0 lg:col-span-6" variants={staggerVariants(0.08)} initial="hidden" animate="visible">
          <motion.div variants={heroItemVariants}>
            <Eyebrow accent="gold" dark>
              Mr.🆖 DiscussAI · the HKDSE Paper 4 simulator
            </Eyebrow>
          </motion.div>

          <motion.h1 variants={headlineVariants} aria-label="Think it. Hear it. Practise it." className="mt-7">
            <span aria-hidden className="flex flex-col items-start gap-y-3 sm:gap-y-4">
              {HEADLINE.map((row, rowIndex) => (
                <span
                  key={row[0]}
                  className="flex gap-x-[0.2em] font-display text-[3.1rem] font-extrabold tracking-[-0.035em] sm:text-[4.4rem] lg:text-[4rem] xl:text-[4.9rem]"
                >
                  {row.map((word) => (
                    <motion.span key={word} variants={tileVariants} className="inline-block">
                      <Tile tone={rowIndex === 2 ? "gold" : "paper"}>{word}</Tile>
                    </motion.span>
                  ))}
                </span>
              ))}
            </span>
          </motion.h1>

          <motion.p variants={heroItemVariants} className="mt-7 text-xl font-semibold text-chalk sm:text-2xl">
            Speak like a <span className="text-gold">5**</span> — anytime, anywhere.
          </motion.p>

          <motion.p variants={heroItemVariants} className="mt-4 max-w-xl text-lg leading-relaxed text-chalk/70">
            Don&apos;t just practise. Simulate. Think a topic through with Guided questions, hear four AI
            candidates grow your ideas into a Paper 4 discussion, then practise it: a worksheet cut from your
            own discussion, to play online or print.
          </motion.p>

          <motion.div variants={heroItemVariants} className="mt-8 flex flex-wrap items-center gap-4">
            <SignInButton>
              <GoogleIcon />
              Get started free
            </SignInButton>
            <a
              href="#journey"
              className="group inline-flex h-12 items-center gap-2 rounded-xl px-4 text-base font-semibold text-chalk/85 outline-none transition-colors hover:text-chalk focus-visible:ring-2 focus-visible:ring-chalk/60"
            >
              See how it works
              <ArrowRight className="size-4 transition-transform group-hover:translate-x-1" aria-hidden />
            </a>
          </motion.div>

          <motion.p
            variants={heroItemVariants}
            className="mt-5 inline-flex max-w-xl items-start gap-2 rounded-2xl bg-white/[0.07] px-4 py-2 text-sm text-chalk/80 ring-1 ring-white/10"
          >
            <Coins className="mt-0.5 size-4 shrink-0 text-gold" aria-hidden />
            <span>{creditsLine(welcomeCredits, { discussion: generationCost, response: responseCost, worksheet: worksheetCost })}</span>
          </motion.p>
        </motion.div>

        <motion.div
          className="min-w-0 lg:col-span-6"
          initial={{ opacity: 0, y: 30 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1], delay: 0.35 }}
        >
          <HeroComposite className="mx-auto hidden md:block" />
          <HeroCompositeSmall className="mx-auto md:hidden" />
        </motion.div>
      </div>
    </section>
  );
}
