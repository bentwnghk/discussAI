import { z } from "zod";

const speakerSchema = z.enum([
  "Candidate A",
  "Candidate B",
  "Candidate C",
  "Candidate D",
]);

export const dialogueItemSchema = z.object({
  text: z.string().min(1),
  speaker: speakerSchema,
});

export const learningNotesSchema = z.object({
  ideas: z
    .string()
    .min(1)
    .describe(
      "Raw HTML string (markdown is FORBIDDEN). Structure: <strong> for key topics, <em> for emphasis, <br><br> between major points, <br> after every bullet/numbered item, &nbsp;&nbsp;&nbsp;&nbsp; for indentation of sub-points. Plain newlines do NOT create line breaks when rendered - always use <br> tags."
    ),
  language: z
    .string()
    .min(1)
    .describe(
      'Raw HTML string containing exactly one <table> built with <table>, <tr>, <th>, <td> tags and columns "English | 中文 | Usage Example". Markdown pipe tables (|) are FORBIDDEN.'
    ),
  communication_strategies: z
    .string()
    .min(1)
    .describe(
      "Raw HTML string (markdown is FORBIDDEN). Each strategy MUST be its own block: <strong>Strategy name (中文名稱)</strong> followed by <em>example phrases</em> and a Traditional Chinese explanation. Separate strategies with <br><br> and separate examples with <br>. Never use markdown asterisks (** or *) and never rely on plain newlines for layout - always use <br> tags."
    ),
});

export const dialogueSchema = z.object({
  scratchpad: z.string(),
  // The schema goes out as a strict json_schema, and OpenAI (gpt-5.1) refuses
  // the whole request when a key is missing from "required", which is what
  // .optional() and .default() turn it into. So "topic" is required and
  // nullable on the wire, while a model that goes by the prompt instead of the
  // schema can still leave it out: the key then reads as null rather than
  // failing validation, and the session keeps its default title.
  topic: z
    .preprocess((value) => value ?? null, z.string().nullable())
    .describe(
      "The discussion topic stated in one short sentence of plain English, extracted from the input material. null only when the input states no topic."
    ),
  dialogue: z.array(dialogueItemSchema).min(4),
  learning_notes: learningNotesSchema,
});

const responseSpeakerSchema = z.enum(["Speaker"]);

export const responseItemSchema = z.object({
  text: z.string().min(1),
  speaker: responseSpeakerSchema,
});

export const individualResponseSchema = z.object({
  scratchpad: z.string(),
  response: z.array(responseItemSchema).min(2),
  learning_notes: learningNotesSchema,
});

export const adjustedContentSchema = z.object({
  scratchpad: z.string(),
  items: z
    .array(
      z.object({
        text: z.string().min(1),
        speaker: z.enum([...speakerSchema.options, ...responseSpeakerSchema.options]),
      })
    )
    .min(2),
  learning_notes: learningNotesSchema,
});

export const adjustLevelSchema = z.enum(["simpler", "advanced"]);

export const saveAdjustedVersionSchema = z.object({
  level: adjustLevelSchema,
  transcript: z
    .array(
      z.object({
        text: z.string().min(1),
        speaker: z.enum([...speakerSchema.options, ...responseSpeakerSchema.options]),
      })
    )
    .min(1),
  learningNotes: z.object({
    ideas: z.string(),
    language: z.string(),
    communication_strategies: z.string(),
  }),
  audioUrl: z
    .string()
    .regex(/^\/api\/audio\/[A-Za-z0-9-]+\.mp3$/)
    .nullable(),
  charactersCount: z.number().int().min(0),
  creditsUsed: z.number().min(0).optional(),
});

export const questionExtractionSchema = z.object({
  questions: z.array(z.string()),
});

export const wizardPromptsSchema = z.object({
  topic: z.string().min(1),
  context: z.string(),
  prompts: z
    .array(
      z.object({
        prompt: z.string().min(1),
        hints: z.array(z.string().min(1)).min(1).max(4),
      })
    )
    .min(1)
    .max(8),
});

export const studentIdeasSchema = z
  .array(
    z.object({
      prompt: z.string().max(2000),
      idea: z.string().trim().min(1).max(4000),
    })
  )
  .min(1)
  .max(8);

export const worksheetDraftSchema = z.object({
  blanks: z
    .array(
      z.object({
        turn: z.number().int().describe("1-based number of the transcript turn"),
        words: z
          .array(z.string().min(1))
          .describe(
            "Words copied exactly from that turn, one word each, in the order they appear"
          ),
      })
    )
    .min(1),
  prompts: z
    .array(
      z.object({
        prompt: z.string().min(1),
        ideas: z
          .array(
            z.object({
              sentences: z
                .array(
                  z.object({
                    kind: z.enum(["scramble", "translate"]),
                    english: z.string().min(1),
                    chinese: z.string().min(1),
                    blankWords: z
                      .array(z.string())
                      .describe(
                        'For "translate": 2-4 content words of the English sentence to blank out. Empty for "scramble".'
                      ),
                  })
                )
                .min(1)
                .max(3),
            })
          )
          .min(1)
          .max(3),
      })
    )
    .min(1)
    .max(8),
  matching: z
    .array(
      z.object({
        strategy: z.string().min(1),
        example: z.string().min(1),
        speaker: z.string(),
      })
    )
    .min(2)
    .max(8),
});

export const answerJudgeSchema = z.object({
  accepted: z
    .array(z.boolean())
    .describe("One entry per blank, in order: true when the student's word is an acceptable answer there"),
});

export const practiceCoachSchema = z.object({
  message: z
    .string()
    .min(1)
    .describe("The hint or the feedback, in simple English, two or three short sentences"),
  chinese: z
    .string()
    .describe("The same point in one short Traditional Chinese (Hong Kong) sentence"),
});
