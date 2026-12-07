"use client";

import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ScrollArea } from "@/components/ui/scroll-area";
import { FileText } from "lucide-react";
import type { DialogueItem } from "@/types";
import { SPEAKER_COLORS } from "@/types";

interface TranscriptDisplayProps {
  items: DialogueItem[];
}

export function TranscriptDisplay({ items }: TranscriptDisplayProps) {
  const isSingleSpeaker = items.length > 0 && items[0].speaker === "Speaker";

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <FileText className="h-5 w-5" aria-hidden /> Transcript 逐字稿
        </CardTitle>
      </CardHeader>
      <CardContent>
        <ScrollArea className={isSingleSpeaker ? undefined : "h-[400px] rounded-md"}>
          <div className={`space-y-3 pr-4 ${isSingleSpeaker ? "" : ""}`}>
            {items.map((item, index) => (
              <div
                key={index}
                className={`rounded-lg border-l-4 p-3 ${
                  SPEAKER_COLORS[item.speaker as keyof typeof SPEAKER_COLORS] ||
                  ""
                }`}
              >
                {!isSingleSpeaker && (
                  <p className="font-semibold text-sm">{item.speaker}:</p>
                )}
                <p className="text-sm mt-1">{item.text}</p>
              </div>
            ))}
          </div>
        </ScrollArea>
      </CardContent>
    </Card>
  );
}
