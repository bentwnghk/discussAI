import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import {
  extractQuestions,
  generateAdjustedContent,
  generateDialogue,
  generateIndividualResponse,
  generatePracticeCoaching,
  generateWizardPrompts,
  generateWorksheet,
} from "@/lib/ai/dialogue-generator";
import type { DialogueItem, LearningNotes, Speaker } from "@/types";

// generateObject() sends its Zod schema to the provider as a strict json_schema
// (the AI SDK's default), and OpenAI refuses the whole request when a single
// object key is missing from "required": "Invalid schema for response_format
// 'response': ... 'required' is required to be supplied and to be an array
// including every key in properties". .optional() and .default() keys are left
// out of it, so this watches the schema on the wire, not the schema files.

type Json = Record<string, unknown>;

const NOTES: LearningNotes = {
  ideas: "Ideas",
  language: "Language",
  communication_strategies: "Strategies",
};

const TURNS: DialogueItem[] = (
  ["Candidate A", "Candidate B", "Candidate C", "Candidate D"] as Speaker[]
).map((speaker) => ({ text: "A turn.", speaker }));

const DIALOGUE = {
  scratchpad: "Plan",
  topic: "Whether school uniforms should be abolished",
  dialogue: TURNS,
  learning_notes: NOTES,
};

const RESPONSE = {
  scratchpad: "Plan",
  response: [
    { text: "Yes.", speaker: "Speaker" },
    { text: "Uniforms cost less.", speaker: "Speaker" },
  ],
  learning_notes: NOTES,
};

const WORKSHEET = {
  blanks: [{ turn: 1, words: ["turn"] }],
  prompts: [
    {
      prompt: "Why?",
      ideas: [
        {
          sentences: [
            {
              kind: "scramble",
              english: "Uniforms cost less than fashion.",
              chinese: "校服比時裝便宜。",
              blankWords: [],
            },
          ],
        },
      ],
    },
  ],
  matching: [
    { strategy: "Agreeing (同意)", example: "A turn", speaker: "Candidate A" },
    { strategy: "Asking (提問)", example: "A turn", speaker: "Candidate B" },
  ],
};

/** What the provider answers, one chat completion per call, in order.
 *  A bare string stands in for a completion truncated mid-JSON: the model ran
 *  out of output tokens (finish_reason "length") and the content is raw text.
 */
const replies: unknown[] = [];
/** The request bodies the SDK sent, in the same order. */
let requests: Json[] = [];

beforeEach(() => {
  vi.stubEnv("OPENAI_API_KEY", "test-key");
  vi.stubEnv("OPENAI_BASE_URL", "https://llm.example.test/v1");
  vi.stubEnv("OPENAI_MODEL_NORMAL", "gemini-3-flash");
  vi.stubEnv("OPENAI_MODEL_DEEP", "gpt-5.1");
  vi.stubEnv("OPENAI_RESPONSE_FORMAT", "json_schema");
  vi.stubEnv("OPENAI_REASONING_EFFORT", "");
  replies.length = 0;
  requests = [];

  vi.stubGlobal(
    "fetch",
    vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) => {
      requests.push(JSON.parse(String(init?.body)) as Json);
      const reply = replies.shift();
      return new Response(
        JSON.stringify({
          id: "chatcmpl-test",
          object: "chat.completion",
          created: 0,
          model: "test-model",
          choices: [
            {
              index: 0,
              message: {
                role: "assistant",
                content:
                  typeof reply === "string" ? reply : JSON.stringify(reply),
              },
              finish_reason: typeof reply === "string" ? "length" : "stop",
              logprobs: null,
            },
          ],
          usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
        }),
        { status: 200, headers: { "content-type": "application/json" } }
      );
    })
  );
});

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
});

function sentSchema(index: number): Json {
  const format = requests[index]?.response_format as Json | undefined;
  expect(format?.type).toBe("json_schema");
  return (format?.json_schema as Json).schema as Json;
}

/**
 * Paths of the object keys that "required" leaves out, anywhere in a JSON
 * schema. Empty means every key is required.
 */
function optionalKeys(node: unknown, path = "$"): string[] {
  if (Array.isArray(node)) {
    return node.flatMap((child, i) => optionalKeys(child, `${path}[${i}]`));
  }
  if (node === null || typeof node !== "object") return [];

  const object = node as Json;
  const properties = object.properties as Json | undefined;
  const violations: string[] = [];
  if (object.type === "object" && properties) {
    const required = new Set((object.required as string[] | undefined) ?? []);
    for (const key of Object.keys(properties)) {
      if (!required.has(key)) {
        violations.push(`${path} leaves "${key}" out of "required"`);
      }
    }
  }
  for (const [key, child] of Object.entries(object)) {
    violations.push(...optionalKeys(child, `${path}/${key}`));
  }
  return violations;
}

describe("schemas sent to the provider", () => {
  test("list every object key as required, as strict json_schema demands", async () => {
    replies.push(
      DIALOGUE, // discussion, Deeper
      DIALOGUE, // discussion, Normal
      RESPONSE,
      { scratchpad: "Plan", items: TURNS, learning_notes: NOTES },
      { questions: ["Should school uniforms be abolished?"] },
      {
        topic: "School uniforms",
        context: "Context",
        prompts: [{ prompt: "Why?", hints: ["cost"] }],
      },
      WORKSHEET,
      { message: "Nice.", chinese: "好。" }
    );

    await generateDialogue("text", "Deeper");
    await generateDialogue("text", "Normal");
    await generateIndividualResponse("text", "Deeper");
    await generateAdjustedContent({
      level: "simpler",
      sessionType: "discussion",
      mode: "Deeper",
      items: TURNS,
      notes: NOTES,
    });
    await extractQuestions("text");
    await generateWizardPrompts("discussion", "text", undefined);
    await generateWorksheet({
      level: "original",
      sessionType: "discussion",
      items: TURNS,
      notes: NOTES,
    });
    await generatePracticeCoaching({
      mode: "hint",
      exercise: "Fill in the blanks",
      task: "task",
      context: "context",
      correctAnswer: "ban",
      studentAnswer: "",
      correct: false,
      final: false,
      hintLevel: 1,
    });

    // The first request is the one this bug was reported on.
    expect(requests).toHaveLength(8);
    expect(requests[0].model).toBe("gpt-5.1");

    const optional = requests.flatMap((_request, index) =>
      optionalKeys(sentSchema(index), `request ${index}`)
    );
    expect(optional).toEqual([]);
  });
});

describe("generateWorksheet", () => {
  test("uses OPENAI_MODEL_WORKSHEET when set, instead of the dialogue models", async () => {
    vi.stubEnv("OPENAI_MODEL_WORKSHEET", "worksheet-model");
    replies.push(WORKSHEET);
    await generateWorksheet({
      level: "original",
      sessionType: "discussion",
      items: TURNS,
      notes: NOTES,
    });
    expect(requests[0].model).toBe("worksheet-model");
  });

  test("falls back to FALLBACK_MODEL, ignoring the dialogue models", async () => {
    vi.stubEnv("FALLBACK_MODEL", "fallback-model");
    replies.push(WORKSHEET);
    await generateWorksheet({
      level: "original",
      sessionType: "response",
      items: TURNS,
      notes: NOTES,
    });
    expect(requests[0].model).toBe("fallback-model");
  });
});

describe("generateDialogue", () => {
  test("keeps the topic the model states", async () => {
    replies.push(DIALOGUE);

    await expect(generateDialogue("text", "Deeper")).resolves.toMatchObject({
      topic: "Whether school uniforms should be abolished",
    });
  });

  // Lenient models (gemini) go by the prompt rather than the schema and may
  // drop the key; the session then keeps its default title.
  test.each([
    ["leaves out", undefined],
    ["nulls", null],
  ])("still parses when the model %s the topic", async (_case, topic) => {
    replies.push({ ...DIALOGUE, topic });

    await expect(generateDialogue("text", "Normal")).resolves.toMatchObject({
      topic: null,
    });
  });

  // A thinking model (gemini thinks by default) spends its hidden reasoning
  // tokens from the same output budget and can run out partway through the
  // JSON. The API call itself succeeds, so maxRetries never fires and the
  // repair helper cannot restore the missing tail.
  test("retries an answer truncated mid-JSON with a doubled output budget", async () => {
    replies.push('{"scratchpad":"Plan","topic":"T","dialogue":[{"text":" cut');
    replies.push(DIALOGUE);

    await expect(generateDialogue("text", "Normal")).resolves.toMatchObject({
      topic: "Whether school uniforms should be abolished",
    });
    // gemini-3-flash counts as a thinking model: 16000 up front, then doubled.
    expect(requests).toHaveLength(2);
    expect(requests[0].max_tokens).toBe(16000);
    expect(requests[1].max_tokens).toBe(32000);
  });

  test("rethrows a short error when the retried answer truncates again", async () => {
    const truncated = '{"scratchpad":"Plan","topic":"T","dialogue":[{"text":" cut';
    replies.push(truncated, truncated);

    await expect(generateDialogue("text", "Normal")).rejects.toThrow(
      "The AI response was cut off before it finished. Please try again."
    );
    expect(requests).toHaveLength(2);
  });
});
