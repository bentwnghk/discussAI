import { describe, expect, it } from "vitest";
import JSZip from "jszip";
import { generateDocx } from "./docx-generator";
import type { DialogueItem } from "@/types";

const ITEMS: DialogueItem[] = [
  { speaker: "Candidate A", text: "Travelling broadens our horizons because we experience new cultures first-hand." },
  { speaker: "Candidate B", text: "I agree. When we visit another country, we have to communicate in English every day." },
  { speaker: "Candidate C", text: "However, travelling is expensive. Reading books can broaden our horizons too." },
  { speaker: "Candidate D", text: "That's true, but seeing a place with your own eyes is unforgettable." },
];

const NOTES = {
  ideas:
    "<strong>1. Broadens horizons 擴闊視野</strong><br>" +
    "• We experience new cultures first-hand<br>" +
    "　　<em>Travelling helps us learn about different cultures.</em><br>" +
    "　　這句的意思是旅遊讓我們親身了解不同文化<br>" +
    "<strong>2. Improves language 語言能力</strong><br>" +
    "• We practise English every day abroad",
  language:
    "<table><tr><th>Word</th><th>Meaning</th></tr>" +
    "<tr><td>horizon</td><td>the line where the sky seems to meet the earth</td></tr>" +
    "<tr><td>perspective</td><td>a particular way of thinking about something</td></tr>" +
    "<tr><td>first-hand</td><td>gained from your own personal experience</td></tr></table><br>" +
    "<strong>Useful patterns 常用句式</strong><br>" +
    "• <em>From my perspective, travelling is the best teacher.</em>",
  communication_strategies:
    "<strong>1. Agreeing 表示同意</strong><br>" +
    "• Show you agree before adding your own point<br>" +
    "　　<em>That's a good point. I'd just add that ...</em>",
};

const TITLE = "Travelling broadens horizons";

async function documentXmlOf(buffer: Buffer): Promise<string> {
  const zip = await JSZip.loadAsync(buffer);
  return (await zip.file("word/document.xml")?.async("string")) ?? "";
}

describe("generateDocx", () => {
  it("produces a valid docx with the worksheet-style design system", async () => {
    const buffer = await generateDocx(
      ITEMS,
      NOTES,
      TITLE,
      "Travelling broadens our horizons. Discuss.\nYou may consider cost, language and experience.",
      "AB12CD",
      "https://example.com",
      "discussion"
    );
    const zip = await JSZip.loadAsync(buffer);
    const document = await documentXmlOf(buffer);
    const styles = (await zip.file("word/styles.xml")?.async("string")) ?? "";
    const header = (await zip.file("word/header1.xml")?.async("string")) ?? "";
    const footer = (await zip.file("word/footer1.xml")?.async("string")) ?? "";

    // Valid document skeleton
    expect(document.startsWith("<?xml")).toBe(true);
    expect(document).toContain("<w:document");

    // Front page: kicker, title, meta line, task card, QR quick link
    expect(document).toContain("STUDY NOTES · 學習筆記");
    expect(document).toContain(TITLE);
    expect(document).toContain("Group Discussion 小組討論");
    expect(document).toContain("Task 任務");
    expect(document).toContain("Discuss.");
    expect(document).toContain("Listen to the audio");
    expect(document).toContain("AB12CD");
    expect(document).toContain("https://example.com/listen");

    // Sections with accent-underlined headings
    expect(document).toContain("Transcript");
    expect(document).toContain("4 turns");
    expect(document).toContain("Study Notes");
    expect(document).toContain("Ideas");
    expect(document).toContain("Language");
    expect(document).toContain("Communication Strategies");

    // Transcript turns label every speaker; the turn number is a uniformly
    // black filled circle whose knocked-out number shows white
    for (const speaker of ["Candidate A", "Candidate B", "Candidate C", "Candidate D"]) {
      expect(document).toContain(speaker);
    }
    expect(document).toContain("\u2776"); // ❶ — filled-circle turn number
    expect(document).toContain('w:color w:val="000000"'); // circle prints pure black
    expect(document).toContain('w:line="420" w:lineRule="auto"'); // relaxed line spacing in the cards

    // Front page: the worksheet's Name / Class / No. / Date fill-in line
    expect(document).toContain("Name: ");
    expect(document).toContain("  Class: ");
    expect(document).toContain("  No.: ");
    expect(document).toContain("  Date: ");
    expect(document).toContain('w:leader="underscore"');

    // Task card body text is set smaller than the body size to save space
    const taskIdx = document.indexOf("Task 任務");
    expect(document.slice(taskIdx, taskIdx + 4000)).toContain('w:sz w:val="19"');

    // Study notes content renders
    expect(document).toContain("Broadens horizons");
    expect(document).toContain("the line where the sky seems to meet the earth");
    expect(document).toContain("That&apos;s a good point. I&apos;d just add that ...");

    // Design tokens: fonts (worksheet parity)
    expect(styles).toContain('w:ascii="Arial"');
    expect(styles).toContain('w:eastAsia="Microsoft JhengHei"');

    // Design tokens: per-section accents (tab colours) and card fills
    expect(document).toContain('w:color w:val="0284C7"'); // transcript sky
    expect(document).toContain('w:color w:val="D97706"'); // task amber
    expect(document).toContain('w:color w:val="4F46E5"'); // ideas indigo
    expect(document).toContain('w:color w:val="7C3AED"'); // language purple
    expect(document).toContain('w:color w:val="DB2777"'); // strategies pink
    expect(document).toContain('w:fill="FFFBEB"'); // task card
    expect(document).toContain('w:fill="EFF6FF"'); // Candidate A speaker card
    expect(document).toContain('w:fill="EEF2FF"'); // ideas note cards
    expect(document).toContain('w:fill="7C3AED"'); // language table header
    expect(document).toContain('w:fill="F9FAFB"'); // zebra rows
    expect(document).toContain('w:fill="FDF2F8"'); // strategies note cards

    // Header and footer like the worksheet
    expect(header).toContain("Mr.🆖 DiscussAI");
    expect(header).toContain("Study Notes");
    expect(footer).toContain("Page ");
    expect(footer).toContain("PAGE");
  });

  it("renders individual response transcripts as flowing paragraphs", async () => {
    const buffer = await generateDocx(
      [{ speaker: "Speaker", text: "In my opinion, schools should organise more exchange trips." }],
      NOTES,
      "Individual Response Notes",
      null,
      null,
      undefined,
      "response"
    );
    const document = await documentXmlOf(buffer);

    expect(document).toContain("Individual Response 個人回應");
    expect(document).toContain("In my opinion, schools should organise more exchange trips.");
    // The flowing response paragraphs use the same relaxed line spacing as the
    // discussion speaker cards
    expect(document).toContain('w:line="420" w:lineRule="auto"');
    // No group-discussion turn cards, turn counter or name line
    expect(document).not.toContain("turns");
    expect(document).not.toContain('w:fill="EFF6FF"');
  });
});
