"use client";

import { useRef, useState } from "react";
import { Button } from "@/components/ui/button";
import type { CropRect } from "@/lib/image-client";
import { Check, Crop, X } from "lucide-react";

const MIN_SIZE = 0.03;

interface ImageRegionSelectorProps {
  src: string;
  onConfirm: (rect: CropRect | null) => void;
  onCancel: () => void;
}

const clamp = (n: number) => Math.min(1, Math.max(0, n));

export function ImageRegionSelector({ src, onConfirm, onCancel }: ImageRegionSelectorProps) {
  const boxRef = useRef<HTMLDivElement>(null);
  const startRef = useRef<{ x: number; y: number } | null>(null);
  const [rect, setRect] = useState<CropRect | null>(null);

  const point = (e: React.PointerEvent) => {
    const b = boxRef.current!.getBoundingClientRect();
    return { x: clamp((e.clientX - b.left) / b.width), y: clamp((e.clientY - b.top) / b.height) };
  };

  const onPointerDown = (e: React.PointerEvent) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    startRef.current = point(e);
    setRect(null);
  };

  const onPointerMove = (e: React.PointerEvent) => {
    const s = startRef.current;
    if (!s) return;
    const p = point(e);
    setRect({
      x: Math.min(s.x, p.x),
      y: Math.min(s.y, p.y),
      width: Math.abs(p.x - s.x),
      height: Math.abs(p.y - s.y),
    });
  };

  const onPointerUp = () => {
    startRef.current = null;
    setRect((r) => (r && r.width >= MIN_SIZE && r.height >= MIN_SIZE ? r : null));
  };

  return (
    <div className="space-y-2">
      <p className="text-sm font-medium">
        ✂️ Drag on the photo to choose the part to type up
        <br />
        在照片上拖曳，選擇要打成文字的部分
      </p>
      <div
        ref={boxRef}
        className="relative mx-auto w-fit max-w-full touch-none select-none overflow-hidden rounded-md border"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={src}
          alt="Your photo"
          draggable={false}
          className="block max-h-[60vh] max-w-full cursor-crosshair"
        />
        {rect && (
          <div
            className="pointer-events-none absolute border-2 border-primary"
            style={{
              left: `${rect.x * 100}%`,
              top: `${rect.y * 100}%`,
              width: `${rect.width * 100}%`,
              height: `${rect.height * 100}%`,
              boxShadow: "0 0 0 9999px rgba(0,0,0,0.5)",
            }}
          />
        )}
      </div>
      <div className="flex flex-wrap gap-2">
        <Button type="button" size="sm" disabled={!rect} onClick={() => onConfirm(rect)}>
          <Crop className="mr-1.5 h-4 w-4" /> Type up selection 輸入所選部分
        </Button>
        <Button type="button" size="sm" variant="outline" onClick={() => onConfirm(null)}>
          <Check className="mr-1.5 h-4 w-4" /> Use whole photo
        </Button>
        <Button type="button" size="sm" variant="ghost" onClick={onCancel}>
          <X className="mr-1.5 h-4 w-4" /> Cancel
        </Button>
      </div>
    </div>
  );
}
