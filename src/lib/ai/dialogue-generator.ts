import { NoObjectGeneratedError, generateObject } from "ai";
import { createOpenAI } from "@ai-sdk/openai";
import { adjustedContentSchema, dialogueSchema, worksheetDraftSchema, practiceCoachSchema, answerJudgeSchema, individualResponseSchema, questionExtractionSchema, wizardPromptsSchema } from "./schemas";
import { buildPracticeCoachPrompt, buildAnswerJudgePrompt, buildWorksheetPrompt, buildAdjustPrompt, buildDialoguePrompt, buildIndividualResponsePrompt, QUESTION_EXTRACTION_SYSTEM, buildQuestionExtractionPrompt, WIZARD_PROMPTS_SYSTEM, buildWizardPromptsPrompt } from "./prompts";
import { normalizeLearningNotes } from "./notes-formatter";
import { getFallbackModel } from "./models";
import { buildWorksheet } from "@/lib/worksheet/build";
import type {
  AdjustLevel,
  ContentLevel,
  Dialogue,
  DialogueItem,
  DialogueMode,
  LearningNotes,
  SessionType,
  StudentIdea,
  WizardKind,
  Worksheet,
} from "@/types";

function getOpenAIClient(apiKey?: string) {
  return createOpenAI({
    apiKey: apiKey || process.env.OPENAI_API_KEY,
    baseURL: process.env.OPENAI_BASE_URL,
    fetch: getProviderFetch(),
  });
}

function getModelId(mode: DialogueMode) {
  return mode === "Deeper"
    ? process.env.OPENAI_MODEL_DEEP || getFallbackModel()
    : process.env.OPENAI_MODEL_NORMAL || getFallbackModel();
}

// Thinking models spend hidden reasoning tokens out of the same output budget
// as the visible text: OpenAI's o/gpt-5 families, GLM and DeepSeek reasoners,
// and Gemini 2.5 and newer (thinking is on by default there, and proxies relay
// it as reasoning_tokens even though the model name looks unfamiliar).
function isReasoningModel(modelId: string) {
  return /o[1-4]|gpt-5|glm|deepseek|gemini/i.test(modelId);
}

const RESPONSE_FORMAT_MODES = new Set(["json_schema", "json_object", "none", "auto"]);

const STRUCTURED_OUTPUT_MODEL_PATTERN = /^(gpt-4\.1|gpt-4o|gpt-[5-9]|o[1-9](?:-mini)?|chatgpt|glm)/i;

function resolveTargetFormat(mode: string, model?: string): string {
  if (mode !== "auto") return mode;
  return model && STRUCTURED_OUTPUT_MODEL_PATTERN.test(model) ? "json_schema" : "json_object";
}

function getProviderFetch() {
  const formatMode = (process.env.OPENAI_RESPONSE_FORMAT ?? "json_schema").toLowerCase();
  const rewriteFormat = RESPONSE_FORMAT_MODES.has(formatMode) && formatMode !== "json_schema";

  const pattern = process.env.OPENAI_ALWAYS_THINKING_MODELS;
  const alwaysThinking =
    pattern === "" ? null : new RegExp(pattern ?? "^glm-.*x$", "i");

  const noTempPattern = process.env.OPENAI_NO_TEMPERATURE_MODELS;
  const noTemperature =
    noTempPattern === "" ? null : new RegExp(noTempPattern ?? "^claude", "i");

  return async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    if (init?.body && typeof init.body === "string") {
      try {
        const body = JSON.parse(init.body) as {
          model?: string;
          response_format?: { type?: string };
          reasoning_effort?: string;
          temperature?: number;
        };
        let changed = false;

        if (rewriteFormat && body.response_format?.type === "json_schema") {
          const target = resolveTargetFormat(formatMode, body.model);
          if (target === "json_object") {
            body.response_format = { type: "json_object" };
            changed = true;
          } else if (target === "none") {
            delete body.response_format;
            changed = true;
          }
        }

        if (
          body.reasoning_effort === "none" &&
          alwaysThinking !== null &&
          typeof body.model === "string" &&
          alwaysThinking.test(body.model)
        ) {
          body.reasoning_effort = "low";
          changed = true;
        }

        if (
          typeof body.temperature === "number" &&
          noTemperature !== null &&
          typeof body.model === "string" &&
          noTemperature.test(body.model)
        ) {
          delete body.temperature;
          changed = true;
        }

        if (changed) {
          init = { ...init, body: JSON.stringify(body) };
        }
      } catch {
        // non-JSON body; send unchanged
      }
    }
    return fetch(input, init);
  };
}

function getReasoningProviderOptions() {
  const effort = process.env.OPENAI_REASONING_EFFORT;
  if (!effort) return undefined;
  return { openai: { reasoningEffort: effort as "none" | "low" | "medium" | "high" } };
}

function extractJsonFromText(text: string): string | null {
  const fences = [...text.matchAll(/```(?:json)?\s*([\s\S]*?)```/gi)].map((m) => m[1]);
  let candidate =
    fences.length > 0
      ? fences.sort((a, b) => b.length - a.length)[0].trim()
      : text;

  const start = candidate.search(/[{[]/);
  if (start === -1) return null;
  candidate = candidate.slice(start);

  const end = Math.max(candidate.lastIndexOf("}"), candidate.lastIndexOf("]"));
  if (end !== -1) candidate = candidate.slice(0, end + 1);

  return candidate;
}

const repairModelText = async ({ text }: { text: string }): Promise<string | null> =>
  extractJsonFromText(text);

const MAX_OUTPUT_TOKENS_CAP = 32000;

function isLengthTruncation(error: unknown) {
  return (
    NoObjectGeneratedError.isInstance(error) && error.finishReason === "length"
  );
}

/**
 * The output budget covers the model's hidden reasoning tokens too, so a
 * thinking model can exhaust it partway through the JSON (finishReason
 * "length") and return cut-off, unparsable text. The API call itself
 * succeeded, so maxRetries never fires, and the repair helper cannot
 * restore a missing tail — the truncated keys would fail schema validation
 * anyway. One retry with a doubled budget gives the model room to finish;
 * a still-truncated answer is rethrown as a short message, since the raw
 * error embeds the whole unusable text.
 */
async function withLengthRetry<T>(
  maxOutputTokens: number,
  attempt: (maxOutputTokens: number) => Promise<T>
): Promise<T> {
  const truncationError = (cause: unknown) =>
    new Error("The AI response was cut off before it finished. Please try again.", {
      cause,
    });

  try {
    return await attempt(maxOutputTokens);
  } catch (error) {
    if (!isLengthTruncation(error)) throw error;
    const retryBudget = Math.min(maxOutputTokens * 2, MAX_OUTPUT_TOKENS_CAP);
    if (retryBudget <= maxOutputTokens) throw truncationError(error);
    try {
      return await attempt(retryBudget);
    } catch (retryError) {
      throw isLengthTruncation(retryError) ? truncationError(retryError) : retryError;
    }
  }
}

export async function generateDialogue(
  text: string,
  mode: DialogueMode,
  apiKey?: string,
  studentIdeas?: StudentIdea[]
): Promise<Dialogue> {
  const openai = getOpenAIClient(apiKey);
  const modelId = getModelId(mode);
  const isReasoning = isReasoningModel(modelId);

  const { system, user } = buildDialoguePrompt(text, studentIdeas);

  const { object } = await withLengthRetry(
    isReasoning ? 16000 : 8000,
    (maxOutputTokens) =>
      generateObject({
        model: openai.chat(modelId),
        schema: dialogueSchema,
        system,
        prompt: user,
        ...(isReasoning ? {} : { temperature: 0.5 }),
        maxOutputTokens,
        maxRetries: 2,
        providerOptions: getReasoningProviderOptions(),
        experimental_repairText: repairModelText,
      })
  );

  const result = object as Dialogue;
  return { ...result, learning_notes: normalizeLearningNotes(result.learning_notes) };
}

export async function generateIndividualResponse(
  text: string,
  mode: DialogueMode,
  apiKey?: string,
  studentIdeas?: StudentIdea[]
) {
  const openai = getOpenAIClient(apiKey);
  const modelId = getModelId(mode);
  const isReasoning = isReasoningModel(modelId);

  const { system, user } = buildIndividualResponsePrompt(text, mode, studentIdeas);

  const { object } = await withLengthRetry(
    isReasoning ? 8000 : 4000,
    (maxOutputTokens) =>
      generateObject({
        model: openai.chat(modelId),
        schema: individualResponseSchema,
        system,
        prompt: user,
        ...(isReasoning ? {} : { temperature: 0.5 }),
        maxOutputTokens,
        maxRetries: 2,
        providerOptions: getReasoningProviderOptions(),
        experimental_repairText: repairModelText,
      })
  );

  return { ...object, learning_notes: normalizeLearningNotes(object.learning_notes) };
}

export async function generateAdjustedContent(
  params: {
    level: AdjustLevel;
    sessionType: SessionType;
    mode: DialogueMode;
    items: DialogueItem[];
    notes: LearningNotes;
    taskText?: string | null;
  },
  apiKey?: string
): Promise<{ items: DialogueItem[]; learningNotes: LearningNotes }> {
  const openai = getOpenAIClient(apiKey);
  const modelId = getModelId(params.mode);
  const isReasoning = isReasoningModel(modelId);
  const isResponse = params.sessionType === "response";

  const { system, user } = buildAdjustPrompt(
    params.level,
    params.sessionType,
    params.items,
    params.notes,
    params.taskText
  );

  const { object } = await withLengthRetry(
    isReasoning ? 16000 : isResponse ? 4000 : 8000,
    (maxOutputTokens) =>
      generateObject({
        model: openai.chat(modelId),
        schema: adjustedContentSchema,
        system,
        prompt: user,
        ...(isReasoning ? {} : { temperature: 0.5 }),
        maxOutputTokens,
        maxRetries: 2,
        providerOptions: getReasoningProviderOptions(),
        experimental_repairText: repairModelText,
      })
  );

  if (object.items.length !== params.items.length) {
    throw new Error("The adjusted version did not keep the original structure. Please try again.");
  }

  const items = object.items.map((item, i) => ({
    text: item.text,
    speaker: params.items[i].speaker,
  }));

  return { items, learningNotes: normalizeLearningNotes(object.learning_notes) };
}

export async function generateWorksheet(
  params: {
    level: ContentLevel;
    sessionType: SessionType;
    items: DialogueItem[];
    notes: LearningNotes;
    taskText?: string | null;
  },
  apiKey?: string
): Promise<Worksheet> {
  const openai = getOpenAIClient(apiKey);
  const modelId = process.env.OPENAI_MODEL_WORKSHEET || getFallbackModel();
  const isReasoning = isReasoningModel(modelId);

  const { system, user } = buildWorksheetPrompt(
    params.sessionType,
    params.items,
    params.notes,
    params.taskText
  );

  const { object } = await withLengthRetry(
    isReasoning ? 16000 : 8000,
    (maxOutputTokens) =>
      generateObject({
        model: openai.chat(modelId),
        schema: worksheetDraftSchema,
        system,
        prompt: user,
        ...(isReasoning ? {} : { temperature: 0.4 }),
        maxOutputTokens,
        maxRetries: 2,
        providerOptions: getReasoningProviderOptions(),
        experimental_repairText: repairModelText,
      })
  );

  const blanks = params.items.map(
    (_item, i) => object.blanks.find((entry) => entry.turn === i + 1)?.words ?? []
  );

  return buildWorksheet(
    params.items,
    {
      blanks,
      prompts: object.prompts,
      matching: object.matching,
    },
    params.level
  );
}

export async function generatePracticeCoaching(
  params: Parameters<typeof buildPracticeCoachPrompt>[0],
  apiKey?: string
): Promise<{ message: string; chinese: string }> {
  const openai = getOpenAIClient(apiKey);
  const modelId =
    process.env.OPENAI_MODEL_PRACTICE || process.env.OPENAI_MODEL_WORKSHEET || getFallbackModel();
  const isReasoning = isReasoningModel(modelId);
  const { system, user } = buildPracticeCoachPrompt(params);

  const { object } = await withLengthRetry(isReasoning ? 4000 : 600, (maxOutputTokens) =>
    generateObject({
      model: openai.chat(modelId),
      schema: practiceCoachSchema,
      system,
      prompt: user,
      ...(isReasoning ? {} : { temperature: 0.5 }),
      maxOutputTokens,
      maxRetries: 1,
      providerOptions: getReasoningProviderOptions(),
      experimental_repairText: repairModelText,
    })
  );
  return { message: object.message.trim(), chinese: object.chinese.trim() };
}

/** Which typed words fit their blanks of a translation sentence, whether or not they are the model answers. */
export async function judgeBlankAnswers(
  params: Parameters<typeof buildAnswerJudgePrompt>[0],
  apiKey?: string
): Promise<boolean[]> {
  const openai = getOpenAIClient(apiKey);
  const modelId =
    process.env.OPENAI_MODEL_PRACTICE || process.env.OPENAI_MODEL_WORKSHEET || getFallbackModel();
  const isReasoning = isReasoningModel(modelId);
  const { system, user } = buildAnswerJudgePrompt(params);

  const { object } = await withLengthRetry(isReasoning ? 4000 : 300, (maxOutputTokens) =>
    generateObject({
      model: openai.chat(modelId),
      schema: answerJudgeSchema,
      system,
      prompt: user,
      ...(isReasoning ? {} : { temperature: 0 }),
      maxOutputTokens,
      maxRetries: 1,
      providerOptions: getReasoningProviderOptions(),
      experimental_repairText: repairModelText,
    })
  );
  return params.modelAnswers.map((_, i) => object.accepted[i] === true);
}

export async function extractQuestions(
  text: string,
  apiKey?: string
): Promise<string[]> {
  const openai = getOpenAIClient(apiKey);
  const modelId = process.env.OPENAI_MODEL_QUESTION_EXTRACTION || process.env.OPENAI_MODEL_NORMAL || getFallbackModel();

  const { object } = await withLengthRetry(2000, (maxOutputTokens) =>
    generateObject({
      model: openai.chat(modelId),
      schema: questionExtractionSchema,
      system: QUESTION_EXTRACTION_SYSTEM,
      prompt: buildQuestionExtractionPrompt(text),
      temperature: 0,
      maxOutputTokens,
      maxRetries: 2,
      providerOptions: getReasoningProviderOptions(),
      experimental_repairText: repairModelText,
    })
  );

  return object.questions;
}

export async function generateWizardPrompts(
  kind: WizardKind,
  text: string,
  question: string | undefined,
  apiKey?: string
) {
  const openai = getOpenAIClient(apiKey);
  const modelId = process.env.OPENAI_MODEL_QUESTION_EXTRACTION || process.env.OPENAI_MODEL_NORMAL || getFallbackModel();

  const { object } = await withLengthRetry(3000, (maxOutputTokens) =>
    generateObject({
      model: openai.chat(modelId),
      schema: wizardPromptsSchema,
      system: WIZARD_PROMPTS_SYSTEM,
      prompt: buildWizardPromptsPrompt(kind, text, question),
      temperature: 0.3,
      maxOutputTokens,
      maxRetries: 2,
      providerOptions: getReasoningProviderOptions(),
      experimental_repairText: repairModelText,
    })
  );

  return kind === "response"
    ? { ...object, prompts: object.prompts.slice(0, 1) }
    : object;
}
