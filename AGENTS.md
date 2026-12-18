This document provides essential guidelines and technical references for AI agents (and human developers) working on the **Mr.🆖 DiscussAI** repository. Adhere to these patterns to ensure consistency, security, and maintainability.

---

## Development Workflow & Commands

The project uses **npm** as the primary package manager (Node >= 18).

### Core Commands

- **Install Dependencies**: `npm install`
- **Development Server**: `npm run dev` (Runs at `http://localhost:3000`)
- **Build Project**: `npm run build`
- **Start Production**: `npm run start`
- **Linting**: `npm run lint`

### Database (Drizzle ORM)

- **Generate Migrations**: `npm run db:generate`
- **Push Schema**: `npm run db:push`
- **Run Migrations**: `npm run db:migrate`
- **Drizzle Studio**: `npm run db:studio`

### Testing

- **Runner**: **Vitest**, set up the standard Next.js way (`vitest.config.ts`: Testing Library, jsdom, `vite-tsconfig-paths`). `npm test` runs once and `npm test:watch` watches. Tests live next to the code they cover as `*.test.ts(x)`: component tests start with a `// @vitest-environment jsdom` line, everything else runs in Node.
- **Database**: no server needed. `src/test/database.ts` gives each test file a private PostgreSQL (PGlite, the real server compiled to WebAssembly) loaded from `scripts/init-db.sql`; the test hands it to the code in place of the app's connection with `vi.mock("@/lib/db", ...)` (see `src/lib/db/user-sessions.test.ts`). `resetTestDatabase()` empties it and runs the init script again, so add any table a test needs to `scripts/init-db.sql`.
- **Browser code**: `src/test/client.ts` stubs what components use that jsdom lacks or refuses: `window.location`, `matchMedia` and the next-auth endpoints (`fetch`), so navigation and requests can be asserted. It also has `stubChartSize` (jsdom lays nothing out, so a chart would measure a zero-sized box and draw nothing), `stubPointerEvent` (Base UI's switch forwards its click as a `PointerEvent`, which jsdom 26 has no global for) and `stubDownloads` (no object URLs or link downloads there; it keeps each file's name and bytes). `src/components/admin/practice-report.test.tsx` uses all three.
- **Charts**: `recharts` is imported by `src/components/admin/practice-overview.tsx` alone. The admin page loads the Practice tab with `next/dynamic`, which keeps the library out of the page's first bundle (its chunk is ~515 KB raw), so do not import it from `practice-ui.tsx`, which the page imports for its loading skeleton. In recharts 3.11 a `Tooltip`'s `content` only type-checks as a function, `content={(props) => <MyTooltip {...props} />}`, with `TooltipContentProps` left at its default generics.
- **Effects that fetch**: `react-hooks/set-state-in-effect` rejects an effect whose body calls a function it can see setting state, even after an `await`. The admin page therefore calls its loaders from its one initial-load effect, and from event handlers and timers; set state inside those, not in a new one-line `useEffect`.
- **Auth settings**: `src/lib/auth.ts` reads `SESSION_MAX_AGE` and `MAX_CONCURRENT_SESSIONS` when it loads. To test another setting: `vi.stubEnv(...)`, `vi.resetModules()`, then import it again (`src/lib/auth.test.ts`).
- **Caveats**: `next-auth` has to stay in `server.deps.inline` (`vitest.config.ts`): it imports `next/server` without the extension, as Next's bundler resolves it and Node's own loader does not. Sonner drops a toast fired before the `Toaster` has subscribed, and effects run in tree order, so anything that toasts on mount goes after the `Toaster`. `jsdom` is held at 26 and `vitest` at 3 on purpose: jsdom 31 optionally depends on `@napi-rs/canvas@^1` while the app uses `^0.1`, and vitest 5 needs `@types/node@^22` while the repo has `^20`.
- **Landing page** (`src/components/landing/`): its mockups are stills of the app, drawn with the light theme's colours pinned (they keep them in dark mode) and the app's own font variables, on a page styled with the `ink`, `paper`, `sheet`, `rule`, `gold` and `chalk` tokens `globals.css` defines; the page's three fonts are loaded by `src/app/page.tsx`, so only that route carries them. `landing-sample.ts` is one sample session and a real `Worksheet`, and the mockups are derived from it with the app's builders (`buildBlankTurns`, `buildSentences`, `buildMatching`), so change the sample there, never inside a mock. `ScaledFrame` draws a canvas at a fixed size and scales it to the room it has. The teacher report's charts are drawn by hand: `recharts` stays out of the page. In a test, stub `IntersectionObserver` (motion's `useInView` throws without it) and mock `qrcode` (jsdom has no canvas); the tests use plain `expect(...).toBe(...)`, not jest-dom matchers.

### Docker

- **Dockerfile**: Multi-stage build on `node:22-alpine`, standalone output, runs as non-root `nextjs` user, exposes port 3000.
- **docker-compose.yml**: Two services — `db` (PostgreSQL 16 Alpine, port 5432, runs `scripts/init-db.sql` on init) and `discussai` (port 3000, depends on healthy db).
- **Build & Run**: `docker compose up --build`

### CI/CD

- **`.github/workflows/docker-image.yml`**: Pushes multi-arch (amd64/arm64) Docker image to Docker Hub on `dev` branch pushes.
- **`.github/workflows/ghcr.yml`**: Pushes Docker image to GitHub Container Registry on `main`/`dev` pushes and `v*` tags.

---

## Project Structure

```
src/
├── proxy.ts                     # Auth proxy (route protection, redirects)
├── app/                        # Next.js App Router (Pages, API routes, Layouts)
│   ├── globals.css             # Tailwind v4 CSS-first config, OKLCH theme variables
│   ├── layout.tsx              # Root layout (fonts, providers, header/footer)
│   ├── page.tsx                # Landing page (redirects to /discuss if authenticated)
│   ├── (app)/                  # Authenticated route group (server-side auth guard in layout; a backstop that also sends a visitor to `/`)
│   │   ├── credits/page.tsx    # Credit purchase page
│   │   ├── discuss/            # Main discussion generation page + history detail
│   │   └── history/            # History listing + individual session view
│   ├── (auth)/                 # Unauthenticated route group
│   │   ├── auth/error/         # Auth error page
│   │   └── login/              # Login page
│   └── api/                    # API route handlers (see Backend section)
├── components/
│   ├── providers.tsx           # Client providers: Session, ApiKey, Credits, Toaster
│   ├── settings-dialog.tsx     # Settings dialog
│   ├── sign-in.tsx             # Sign-in component
│   ├── discuss/                # Core discussion feature components
│   │   ├── audio-player.tsx   # Audio playback for generated dialogue
│   │   ├── file-upload.tsx    # File upload (PDF, DOCX, images)
│   │   ├── learning-notes.tsx # Learning notes display
│   │   └── transcript-display.tsx # Dialogue transcript renderer
│   ├── admin/                  # The staff dashboard's tab components (the page is src/app/(app)/admin/page.tsx, the shell is dashboard.tsx)
│   │   ├── classes-tab.tsx     # Classes tab: CRUD, the members dialog, the join link and its reset
│   │   ├── users-tab.tsx       # Users tab: roles, school, classes, ban; jumps to a user's data
│   │   ├── schools-tab.tsx     # Schools tab: domains, monthly credits, counts (super-admin)
│   │   ├── usage-tab.tsx       # Usage tab: scoped session list (class + Students/Teachers filters)
│   │   ├── purchases-tab.tsx   # Purchases tab: Stripe purchases + the monthly credit ledger (super-admin)
│   │   ├── signins-tab.tsx     # Sign-ins tab (super-admin)
│   │   ├── table-ui.tsx, labels.ts # Sortable headers, HK dates, class labels
│   │   ├── practice-report.tsx # The tab: filter bar, view switch, customisation, CSV export, drill-down wiring
│   │   ├── practice-overview.tsx # Its charts (the only file that imports recharts)
│   │   ├── practice-tables.tsx # Students and Scores tables
│   │   ├── practice-drawers.tsx # A student's and a session's detail panels
│   │   ├── practice-ui.tsx     # Shared parts: chips, score pills, segmented controls, chart cards
│   │   ├── practice-options.ts # Display options (charts, density, columns), remembered by the browser
│   │   └── practice-export.ts  # The tables as CSV
│   ├── history/                # History list, session detail, worksheet card, and `session-tabs.tsx` (the detail page's Task/Transcript/Ideas/Language/Strategies/Worksheet tabs; `?tab=` in the URL; Adjust Level + the floating audio player stay above them via `AdjustableContent`'s `renderSections`/`floatAudio`)
│   ├── landing/                # Public landing/marketing page
│   ├── layout/                 # Header, footer
│   └── ui/                     # Shadcn UI primitives (do not modify directly)
├── hooks/
│   ├── use-api-key.tsx         # React Context for user API key management
│   └── use-credits.tsx         # React Context for credit balance tracking
├── lib/
│   ├── auth.ts                 # NextAuth v5 config (Google OAuth, JWT strategy, Drizzle adapter)
│   ├── stripe.ts               # Stripe client + credit plan definitions
│   ├── utils.ts                # cn() utility (clsx + tailwind-merge)
│   ├── pdf-client.ts           # Client-side PDF processing (pdfjs-dist + canvas)
│   ├── ai/
│   │   ├── dialogue-generator.ts # AI dialogue generation (Vercel AI SDK), incl. generateWorksheet
│   │   ├── prompts.ts          # System/user prompts for HKDSE discussion simulation
│   │   └── schemas.ts          # Zod schemas for dialogue output validation
│   ├── db/
│   │   ├── index.ts            # Drizzle ORM setup (postgres-js driver, schema export)
│   │   ├── schema.ts           # 14 tables: user, account, session, verification_token, schools, classes, class_members, discussion_sessions, credits, credit_transactions, purchases, sign_in_logs, user_sessions
│   │   ├── credits.ts          # Credit system: balance, deduct, refund, purchase tracking, the monthly grant (env or school)
│   │   ├── staff.ts            # Roles, sign-in provisioning, the Users tab's listing, the header's viewer summary
│   │   ├── scope.ts            # The staff permission predicates (canManageUser, canEditClass, sessionScope, …)
│   │   ├── schools.ts          # School CRUD, email-domain normalising and matching
│   │   ├── classes.ts          # Class CRUD, membership, join codes and the /join rules
│   │   ├── user-api-key.ts     # User API key CRUD
│   │   └── user-sessions.ts    # Session rows behind MAX_CONCURRENT_SESSIONS (and bans)
│   ├── export/
│   │   ├── docx-generator.ts   # DOCX generation (transcript + learning notes)
│   │   └── worksheet-docx.ts   # Worksheet DOCX (student + teacher copy)
│   ├── worksheet/
│   │   ├── build.ts            # Validates the AI's worksheet draft (blank positions, scrambles, matching order)
│   │   ├── version.ts          # Transcript/notes/worksheet of one content level of a saved session
│   │   ├── report.ts           # Stored worksheets → the admin practice report, without the answers
│   │   └── report-stats.ts     # That report's filtering, headline numbers, bands, activity and rankings (pure)
│   ├── file-processing/
│   │   ├── index.ts            # File type router (PDF, DOCX, images)
│   │   ├── pdf.ts              # Server-side PDF text extraction (pdf-parse)
│   │   ├── docx.ts             # DOCX text extraction (mammoth)
│   │   └── image-ocr.ts        # Image OCR via OpenAI vision
│   └── tts/
│       └── generate.ts         # TTS via OpenAI-compatible speech API
├── test/
│   ├── client.ts               # Browser stubs for component tests (location, matchMedia, next-auth fetch, chart size, downloads)
│   └── database.ts             # A private PostgreSQL (PGlite) per test file, loaded from scripts/init-db.sql
└── types/
    └── index.ts                # TypeScript types + speaker mappings/colors
scripts/                        # SQL migrations (init-db.sql + incremental migrations)
```

---

## Code Style & Conventions

### 1. TypeScript & Types

- **Strict Mode**: `strict: true` is enabled in `tsconfig.json`. Always provide explicit types for function parameters and return values.
- **Global Types**: Core types (e.g., `DiscussionSession`, `Speaker`, speaker color mappings) are defined in `src/types/index.ts`. Check this file before creating new interfaces.
- **Zod**: Use **Zod v4** for schema validation, especially for AI response parsing (`src/lib/ai/schemas.ts`) and API request bodies.

### 2. React & Next.js

- **App Router**: This project uses the Next.js App Router with route groups `(app)` for authenticated and `(auth)` for unauthenticated pages.
- **Server Components**: Default to Server Components. Only add `"use client"` when browser APIs or React hooks (state, effects) are needed.
- **Route Groups**: `(app)` has a server-side auth guard in its layout. `(auth)` contains login/error pages.

### 3. Components & UI

- **Shadcn UI**: UI primitives are located in `@/components/ui`. Do not modify them directly; extend them or create wrappers.
- **Styling**: Uses **Tailwind CSS v4** with CSS-first configuration (no `tailwind.config.ts`). Theme uses OKLCH color variables. Follow mobile-first responsive design patterns.
- **Dark Mode**: Uses `next-themes` with `darkMode: ["class"]`. Ensure all new UI elements support both light and dark modes using Tailwind `dark:` classes.
- **Icons**: Use **lucide-react**.
- **Fonts**: Poppins (headings) + Inter (body) via `next/font/google`, set on `<html>` in `src/app/layout.tsx`. The landing page loads its own three in `src/app/page.tsx` alone: Bricolage Grotesque (display), Figtree (body) and IBM Plex Mono (labels), as the `font-display`, `font-body` and `font-label` utilities.
- **Animations**: Use `motion` (Framer Motion successor) and `tw-animate-css`.

### 4. State Management

- **Server State**: Next.js RSC with `auth()` calls for session data.
- **Client State**: React Context via custom hooks (`useApiKey`, `useCredits`).
- **Provider Hierarchy**: `SessionProvider` > `ApiKeyProvider` > `CreditsProvider`.

### 5. Imports

- **Path Alias**: Always use the `@/` prefix for absolute imports from the `src` directory.
- **Ordering**:
  1. React/Next.js core
  2. Third-party libraries
  3. Components (Internal/UI)
  4. Hooks
  5. Lib & Utils
  6. Types

---

## Authentication (NextAuth v5)

The project uses **next-auth v5 (beta.32)** with **Google OAuth** as the sole provider.

- **`src/lib/auth.ts`**: Full config with `@auth/drizzle-adapter` (PostgreSQL). Session strategy is **JWT** (not database). Includes `ensureCreditsRecord()` callback to grant welcome credits on first sign-in, `provisionUser()` (src/lib/db/staff.ts) to write `ADMIN_EMAIL` users through as super-admins and place users in a school by email domain, and a `signIn` callback that refuses banned users.
- **Roles** (`src/lib/roles.ts`): `super-admin`, `admin`, `teacher`, `student` — a column on `user`, default `student`. `ADMIN_EMAIL` users are super-admins whatever the row says (written through at sign-in, resolved from the env at read time), so there is always a way in. **The session cookie carries identity only**: role, school and classes are read from the database by `getStaffContext`/`getViewerSummary` (src/lib/db/staff.ts) — the root layout hands them to the header, and every staff API re-checks them — so a role change or ban takes effect at once.
- **`src/proxy.ts`**: Uses NextAuth's `auth()` as the request handler. (Next.js 16 renamed the `middleware` file convention to `proxy`; the old name is deprecated.) Protects every route except the static assets excluded by its matcher and the public routes `/`, `/login`, `/auth/*`, `/listen`, `/join/*`, `/api/auth/*`, `/api/stripe/webhook`, `/api/cron/*` and `/api/public/*`. Returns 401 JSON for unauthenticated API calls; redirects unauthenticated page requests to `/`, the landing page. It takes `req.auth.user`, not the bare `req.auth`, as proof of a session, so a broken Auth.js configuration (an unset `AUTH_SECRET`, for instance) denies access instead of granting it to everyone.
- **Session**: JWT tokens carry `user.id`. Client-side access via `SessionProvider`.
- **Session security** (`src/lib/session-security.ts` reads the env vars; all three are wired through `docker-compose.yml`):
  - `SESSION_MAX_AGE` (seconds, default 259200 = 3 days): a session ends this long after sign-in, however actively it is used. Auth.js slides the JWT expiry forward on every request, so the `jwt` callback checks the sign-in time carried in the token (`sessionStartedAt`) and returns `null` to end the session.
  - `MAX_CONCURRENT_SESSIONS` (default 3, `0` = unlimited): every sign-in inserts a row into `user_sessions` (`src/lib/db/user-sessions.ts`) whatever the limit — the row is what makes a ban or "sign out everywhere" possible — and, when the limit is on, deletes the user's oldest sessions past it. Every request requires its session's row (`token.sessionId`; Auth.js's own `jti` changes per request and cannot be used) to still exist and be unexpired. Signing out deletes the row; banning deletes all the user's rows (`src/lib/db/staff.ts: setUserBanned`); the cron removes expired rows. Sign-in fails if the session cannot be recorded (e.g. the migration has not been applied), while an existing session survives a failed lookup (the error is logged) rather than being signed out.
  - `SESSION_IDLE_TIMEOUT_MINUTES` (default 30, `0` = disabled): `src/components/session-idle-timeout.tsx` records activity in `localStorage` (shared across tabs) and calls `signOut` when it stops, landing on `/`, where `SignedOutNotice` (`src/components/signed-out-notice.tsx`) says why once, through a `sessionStorage` marker. The proxy sends a session that Auth.js has just rejected to `/?reason=expired`, which the same component explains (then drops the query string); a request without any session cookie goes to `/` as well, without a reason. It is mounted in `src/components/providers.tsx` right after the `Toaster`, because sonner drops a toast fired before the `Toaster` has subscribed.

---

## Database (PostgreSQL + Drizzle ORM)

The project uses **PostgreSQL 16** with **Drizzle ORM**.

- **Connection**: `postgres-js` driver configured in `src/lib/db/index.ts`.
- **Schema**: All tables defined in `src/lib/db/schema.ts` (14 tables: `user`, `account`, `session`, `verification_token`, `schools`, `classes`, `class_members`, `discussion_sessions`, `credits`, `credit_transactions`, `purchases`, `sign_in_logs`, `user_sessions`).
- **Schools, classes and roles**: `user.role` (super-admin/admin/teacher/student, default student), `user.schoolId` → `schools`, `user.banned`, `user.schoolManuallyRemoved` (an admin's removal sticks against the domain rule). A school lists email domains; a user signing in from one joins it automatically (`ensureUserSchool`). Classes belong to one school with one teacher; `class_members` is many-to-many (a student may be in several classes, always within their school). Data access in `src/lib/db/staff.ts` (roles, provisioning, the Users listing), `scope.ts` (the permission predicates every staff API checks), `schools.ts` and `classes.ts` (CRUD, membership, join codes, `/join` rules).
- **Staff dashboard** (`/admin`, `src/app/(app)/admin/` + `src/components/admin/`): role-aware tabs — Classes (all staff), Users (super-admin, admin), Schools (super-admin), Usage and Practice (scoped: super-admin everyone, admin their school, teacher their own classes' students, and a teacher is sent no credit or cost figures at all), Purchases and Sign-ins (super-admin). Click-throughs: a school opens its users, a class its Usage, a user their sessions.
- **Data Access**: Server-side queries in `src/lib/db/*.ts` files (e.g., `credits.ts`, `user-api-key.ts`). All database operations should go through these modules.
- **Migrations**: SQL migration files in `scripts/` (e.g., `init-db.sql`, `migrate-add-api-key.sql`, `migrate-add-credits.sql`). Drizzle migrations in `src/lib/db/migrations/`.
- **Config**: `drizzle.config.ts` at project root.

---

## AI Integration (Vercel AI SDK)

- **SDK**: `ai` + `@ai-sdk/openai` — uses `generateObject()` with Zod schemas for structured output.
- **Schemas sent to a model**: the schema goes out as a strict `json_schema`, and OpenAI (so `gpt-5.1`) rejects the whole request when one object key is missing from `required`, which is what `.optional()` and `.default()` produce. A key a model may leave out is `z.preprocess((value) => value ?? null, z.string().nullable())`: required and nullable on the wire, `null` when absent. `src/lib/ai/dialogue-generator.test.ts` checks every schema on the wire.
- **Models**: Two configurable modes via env vars:
  - `OPENAI_MODEL_NORMAL`: Lighter/cheaper model for standard discussions.
  - `OPENAI_MODEL_DEEP`: Reasoning model for deeper analysis.
- **Base URL**: Configurable via `OPENAI_BASE_URL` for OpenAI-compatible endpoints.
- **Prompts**: All AI prompts for HKDSE discussion simulation are in `src/lib/ai/prompts.ts`.
- **Image OCR**: Uses OpenAI vision model for extracting text from uploaded images.
- **TTS**: Uses OpenAI-compatible TTS API (`tts-1`) with 4 distinct voices (nova, alloy, fable, echo) — one per virtual student.

---

## Credits & Payment System (Stripe)

- **Credits**: Users receive `WELCOME_CREDITS` (default 20) on first sign-in. Each generation costs `GENERATION_COST` (default 10) credits.
- **Listen-aloud**: Each play click in the study notes (Language table English/Usage Example cells, Communication Strategies examples) calls `/api/tts` with `charge: true` and costs `TTS_PLAYBACK_COST` (default 0.2) credits, spoken in `TTS_PLAYBACK_VOICE` (default: first `TTS_VOICES` entry), refunded if TTS fails. Credit columns are `numeric(12,1)` to allow fractions.
- **Worksheets**: `WorksheetCard` on the history detail page creates one worksheet per content level (stored in `discussion_sessions.worksheets`, keyed by level) for `WORKSHEET_COST` credits (default 5; `WORKSHEET_RESPONSE_COST`, default 2), refunded if generation fails and added to `adjustmentsCreditsUsed`. One AI call holds the answers for all three exercises (fill in the blanks, word scramble/translation, matching); which exercises go in the Word file is chosen when downloading, and downloading is free. The model only suggests words: `src/lib/worksheet/build.ts` checks them against the transcript and stores token indexes, so the blanks always match the text. Model: `OPENAI_MODEL_WORKSHEET`, falling back to `FALLBACK_MODEL`. Downloading the teacher copy of a kept session (`sourceSessionId` set) additionally needs that source session's answers code (`src/lib/answers-code.ts`: HMAC of the source id with `AUTH_SECRET`, so it is stable without being stored; shown on the owner's WorksheetCard, entered on the student's; `/api/worksheet/docx` answers `403` without it).
- **Online practice**: once a worksheet exists, `WorksheetCard` offers Word (above) or "Play online", which opens `/history/[id]/practice?level=…` (`src/components/practice/`; data from `getPracticeData`, which sends the worksheet, the blanked turns and the audio but never the study notes). Three games: Listen & Fill (per-turn audio, estimated from text length by `estimateSegments` since the stored audio has no timestamps), Sentence Builder (tile scramble + translation blanks), Strategy Match. Pure grading/scoring is in `src/lib/worksheet/practice.ts`: 10 points per item, half on the second try (2 tries), hints cost 2 points (max 3 per item), first-try streak bonus XP. Best result per exercise is saved in `worksheets[level].scores` by `/api/worksheet/score` (kept only when better; a regenerated worksheet starts blank), which also clears the exercise's paused run. Leaving mid-run stores a snapshot of the half-done game in `worksheets[level].runs[exercise]` (`PUT /api/worksheet/run`, debounced ~600ms and flushed on unmount from `useRunSaver`; sanitized by `src/lib/worksheet/run.ts`, which also derives the hub's seeded XP/streak from paused runs). Reopening the game resumes it, with a "Start over" escape hatch; a run with no progress is never stored. That route also adds each finished run's XP to `worksheets[level].xp`, and the practice page seeds its rank bar with it, so XP persists across visits (per worksheet). Hints and the explanation of each answer come from `/api/worksheet/coach` (`generatePracticeCoaching`; the server rebuilds the item from the stored worksheet, so the client never holds the answers it has not been shown yet and the model is told to hide the answer until the last try). Each call costs `PRACTICE_COACH_COST` credits (default 0.1, 0 = free, free with own API key, refunded on failure, logged as `practice_coach`). Model: `OPENAI_MODEL_PRACTICE`, then `OPENAI_MODEL_WORKSHEET`, then `FALLBACK_MODEL`.
- **Practice report**: the dashboard's Practice tab (`src/components/admin/`) shows these scores. `GET /api/admin/practice` reads every in-scope session that has a worksheet (`listSessionsWithWorksheets(viewer)` applies the caller's scope: super-admin everyone, admin their school, teacher their own classes' students) and `buildPracticeReport` (`src/lib/worksheet/report.ts`) turns each stored worksheet into its best scores, XP and paused runs, checking every field and never sending the exercises or answers; the users in scope travel with it (`report.users`) for the browser's class and audience filters. A teacher is sent `practiceCreditsUsed: 0` and the column and drawer line hide (`canSeeCosts`). Only best results are stored, so the report has no attempt counts or score history. The browser filters and aggregates that one fetch (`src/lib/worksheet/report-stats.ts`, pure; days are counted in Hong Kong time), and polls every 30 s while the tab is on screen.
- **Keep as mine**: `/listen` has a button that copies the shown session into the signed-in user's history (a signed-out visitor signs in first, returns to `/listen?code=…&keep=1` and the page saves it on arrival, then opens `/history/[id]`). The copy gets no access code, so it cannot be re-shared on /listen, but has its own audio files (the owner deleting the original does not silence it; expiry counts from the copy date), keeps the worksheets without scores/XP/runs, and starts its cost counters at 0. `discussion_sessions.sourceSessionId` (unique per user, no foreign key) makes keeping idempotent. A session with no audio file left in any version cannot be kept (button disabled on `/listen`, `409` from the route). The copy's Export to Word button is disabled too: the notes DOCX would carry the source session's QR link and code.
- **No audio, no Listen & Fill**: `src/lib/audio-file.ts` says whether a version's audio *file* is still there (stored URL, file on disk, within `AUDIO_TTL_MS`: the URL stays in the database until the cleanup cron clears it). Without it, `getPracticeData` sends `audioUrl: null` and the practice hub disables Listen & Fill, `SessionDetail.levelsWithoutAudio` makes `WorksheetCard` disable the "Fill in the blanks" checkbox, and `/api/worksheet/docx` answers `409` for `blanks`.
- **Own API Key**: Users can bring their own OpenAI API key to bypass credit charges.
- **Monthly Credits**: A member of a school with `schools.monthlyCredits` set, or a user whose email/domain is listed in `SPECIAL_ACCESS_EMAILS`, gets that grant at the start of each month (Hong Kong time) — **the larger of the two applies**, so nobody loses credits when a school is created for their domain. Tracked as a separate pool (`credits.monthlyBalance`/`monthlyGrant`/`monthlyPeriod`) that is spent before `balance` and discarded (never carried over) when the month changes. Rollover is lazy and idempotent (`syncMonthlyCredits` on sign-in, plus inside `getCreditSummary`/`deductCredits`), so no cron is required. A grant **raise** tops members up at once (`applySchoolGrantChange` / `refreshMonthlyGrant`, also run when a user joins a school); a lowering waits for the 1st, never clawed back. Every query inside those transactions runs on the transaction handle (`resolveMonthlyGrant(userId, tx)`) — a global query would queue behind the open transaction on PGlite's single connection and deadlock. Transactions record the monthly portion (`credit_transactions.monthlyAmount`/`monthlyPeriod`) and name the school when its grant wins; pass the generation's transaction id to `refundCredits` so credits return to the pool they came from. Grant/expiry rows (`monthly_grant`/`monthly_reset`) are listed in the Purchase History tab on `/credits` (via `/api/user/purchases`) and the dashboard's Purchases tab.
- **Payment**: Stripe Checkout (one-time payments) in HKD, supporting card, Alipay, and WeChat Pay.
- **Plans**: Two configurable plans (Plan A/B) with credit amounts and HKD pricing set via env vars.
- **Webhook**: `/api/stripe/webhook` handles `checkout.session.completed` and `checkout.session.expired`.
- **Refund**: Credit refund API for failed generations.

---

## Backend & API Patterns

### 1. API Routes

API routes are in `src/app/api/`. Key endpoints:

| Route | Methods | Purpose |
|-------|---------|---------|
| `/api/auth/[...nextauth]` | GET/POST | NextAuth handler |
| `/api/generate` | POST | Main dialogue generation (file upload via FormData) |
| `/api/tts` | POST | Text-to-speech generation |
| `/api/upload-audio` | POST | Upload audio file |
| `/api/audio/[...path]` | GET | Serve audio files (24h TTL, path traversal protection) |
| `/api/history` | GET/POST | List/save discussion sessions |
| `/api/history/[id]` | * | Individual session operations |
| `/api/history/keep` | POST | "Keep as mine" on `/listen`: copies the session behind an access code into the caller's history (`src/lib/db/keep-session.ts`) |
| `/api/stripe/checkout` | POST | Create Stripe Checkout session |
| `/api/stripe/plans` | GET | List available credit plans |
| `/api/stripe/webhook` | POST | Stripe webhook handler |
| `/api/credits/refund` | POST | Refund credits |
| `/api/export/docx` | POST | Generate and download DOCX |
| `/api/worksheet` | GET/POST | Worksheet cost / generate and store a worksheet for one level (`original`/`simpler`/`advanced`) |
| `/api/worksheet/docx` | POST | Download a stored worksheet as Word (chosen exercises; `copy`: `student` or `teacher`) |
| `/api/user/api-key` | GET/PUT | Manage user's own API key |
| `/api/user/credits` | GET | Get credit balance |
| `/api/user/purchases` | GET | Get purchase history |
| `/api/admin/*` | GET/POST/PATCH/PUT/DELETE | Staff data for the dashboard: `discussions` (+`/[id]`, scoped, teachers get no cost figures), `practice` (scoped), `purchases` and `sign-ins` (super-admin), plus management: `schools` (+`/[id]`, super-admin), `users` (+`/[id]` role/school/ban, `/[id]/classes`), `classes` (+`/[id]`, `members`, `available-students`, `join-code`). Scopes are re-checked in the database on every call (README → Dashboard) |
| `/api/classes/join` | GET/POST | The `/join/[code]` link: look the class up, then join it (only accounts on the school's listed domains; see `src/lib/db/classes.ts`) |

**Streamed responses**: `/api/generate` and `/api/respond` stream server-sent events with the headers in `src/lib/sse.ts`. Keep `Cache-Control: no-transform` on anything streamed: since Next.js 16.5 the server gzips route handler responses, and gzip holds a stream back until it ends. The server also streams route handler bodies without their `Content-Length`; nothing here depends on it (audio clips are small, and the rest is read whole).

### 2. File Processing Pipeline

1. **Client-side** (`pdf-client.ts`): Extracts text layer via pdfjs-dist; if insufficient text, renders pages to canvas images for OCR.
2. **Server-side** (`file-processing/`): PDF via `pdf-parse`, DOCX via `mammoth`, images via OpenAI vision.
3. Files temporarily saved to `tmp/uploads/`, processed, then deleted.

### 3. Environment Variables

- Refer to `.env.example` for all available environment variables (~20 variables).
- **Categories**: AI provider (key, base URL, models), auth (NextAuth + Google OAuth), database (`DATABASE_URL`), Stripe/billing (keys, webhook secret, plan pricing), credits config (welcome credits, generation cost).
- **Never commit** `.env` or `.env.local` files.

---

## Security & Safety

- **Secrets**: Do not hardcode API keys or credentials.
- **Validation**: Use Zod to validate all external inputs (user input, file uploads, AI responses).
- **Auth Proxy**: All API routes (except auth/webhook) require authentication. All page routes (except the landing and login pages) redirect unauthenticated users to `/`. Static assets (service worker, icons, fonts) bypass the proxy so signed-out visitors can install the PWA.
- **File Serving**: Audio file serving has path traversal protection and 24h TTL.
- **Destructive Actions**: Avoid `rm -rf` or history rewriting in git unless explicitly requested.

---

## Agent Instructions

- **Read First**: Always read the relevant file and its neighbors before proposing edits.
- **Follow Patterns**: If adding a new component, look at existing components in the appropriate `src/components/` subdirectory for reference implementations.
- **Keep it Focused**: Make small, cohesive changes. Avoid unrelated refactors.
- **Validate**: Run `npm run lint`, `npm test` and `npm run build` to ensure your changes don't break the build or the tests.
- **Database Changes**: If modifying database schema, update `src/lib/db/schema.ts` and run `npm run db:generate` to create a migration. Also add a SQL migration in `scripts/` following the existing naming convention. **Every time a new SQL migration script is added to `scripts/`, `scripts/init-db.sql` must be updated too** (same schema change applied to the fresh-install DDL), because Docker initializes brand-new database volumes from `init-db.sql` only — it does not run the incremental migration scripts.
- **API Routes**: New API routes should follow existing patterns — use Zod for input validation, Drizzle ORM for database access, and proper error handling with appropriate HTTP status codes.
- **Communication**: Summarize what changed, where, and why. Call out tradeoffs, assumptions, and known limitations. If validation could not be run, say so explicitly.
- **Clarity**: Prefer clarity and simplicity over cleverness. Preserve existing behavior unless the task explicitly requires changes.
- **UI Consistency**: Ensure all new UI elements support both light and dark modes using Tailwind `dark:` classes.

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->

<!-- BEGIN:nextjs-agent-upgrade -->

## Next.js upgrade reminders

Upgrade reminders emitted by this project's installed Next.js CLI during `next dev` or `next build` are part of the `experimental.agentUpgrade` workflow. Follow these reminders' instructions while respecting user instructions declining upgrades.

<!-- END:nextjs-agent-upgrade -->
