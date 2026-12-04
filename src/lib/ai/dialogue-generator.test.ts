import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import {
  extractQuestions,
  generateAdjustedContent,
  generateDialogue,
  generateIndividualResponse,
  generateWizardPrompts,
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

/** What the provider answers, one chat completion per call, in order. */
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
                content: JSON.stringify(replies.shift()),
              },
              finish_reason: "stop",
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
      }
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

    // The first request is the one this bug was reported on.
    expect(requests).toHaveLength(6);
    expect(requests[0].model).toBe("gpt-5.1");

    const optional = requests.flatMap((_request, index) =>
      optionalKeys(sentSchema(index), `request ${index}`)
    );
    expect(optional).toEqual([]);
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
});
