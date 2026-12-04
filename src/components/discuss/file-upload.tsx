"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { FileText, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";

interface FileUploadProps {
  files: File[];
  onFilesChange: (files: File[]) => void;
}

const ACCEPTED_TYPES = [
  "image/jpeg",
  "image/png",
  "application/pdf",
  "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
];

const ACCEPTED_EXTENSIONS = ".jpg,.jpeg,.png,.pdf,.docx";

function isImageFile(file: File): boolean {
  return (
    file.type.startsWith("image/") ||
    /\.(jpe?g|png)$/i.test(file.name)
  );
}

export function FileUpload({ files, onFilesChange }: FileUploadProps) {
  const [isDragging, setIsDragging] = useState(false);
  // Object URL for the current file's image preview, if it is an image.
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const previewUrlRef = useRef(previewUrl);
  const fileInputRef = useRef<HTMLInputElement>(null);

  // Keep the ref in sync so the unmount cleanup revokes the latest URL.
  useEffect(() => {
    previewUrlRef.current = previewUrl;
  }, [previewUrl]);

  // Revoke the object URL when the component unmounts.
  useEffect(() => {
    return () => {
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    };
  }, []);

  const addFiles = useCallback(
    (incoming: FileList | File[]) => {
      // Only one file/photo at a time; the current one must be deleted first.
      if (files.length > 0) return;
      const accepted = Array.from(incoming).filter((f) => {
        const ext = `.${f.name.split(".").pop()?.toLowerCase() ?? ""}`;
        return (
          ACCEPTED_TYPES.includes(f.type) ||
          [".jpg", ".jpeg", ".png", ".pdf", ".docx"].includes(ext)
        );
      });
      const [file] = accepted;
      if (!file) return;
      // Mint the preview URL for images as the file is added.
      setPreviewUrl(isImageFile(file) ? URL.createObjectURL(file) : null);
      onFilesChange([file]);
    },
    [files, onFilesChange]
  );

  const handleDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setIsDragging(false);
      addFiles(e.dataTransfer.files);
    },
    [addFiles]
  );

  // Support pasting files (e.g. screenshots or copied files) with Ctrl+V.
  useEffect(() => {
    const handlePaste = (e: ClipboardEvent) => {
      const clipboardFiles = Array.from(e.clipboardData?.files ?? []);
      if (clipboardFiles.length === 0) return;
      e.preventDefault();
      addFiles(clipboardFiles);
    };
    document.addEventListener("paste", handlePaste);
    return () => document.removeEventListener("paste", handlePaste);
  }, [addFiles]);

  const handleChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      if (e.target.files && e.target.files.length > 0) {
        addFiles(e.target.files);
      }
      // Reset the input so picking the same file again fires onChange.
      e.target.value = "";
    },
    [addFiles]
  );

  const removeFile = useCallback(() => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    onFilesChange([]);
  }, [previewUrl, onFilesChange]);

  if (files.length === 0) {
    return (
      <div className="space-y-3">
        <Card
          className={`border-dashed border-2 p-8 text-center cursor-pointer transition-colors ${
            isDragging
              ? "border-primary bg-primary/5"
              : "border-muted-foreground/25 hover:border-primary/50"
          }`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={handleDrop}
          onClick={() => fileInputRef.current?.click()}
        >
          <div className="space-y-2">
            <div className="text-4xl">📸</div>
            <p className="text-sm text-muted-foreground">
              Drag &amp; drop or paste a file here, or click to browse
              <br />
              拖放或貼上檔案到此處，或點擊瀏覽
            </p>
            <p className="text-xs text-muted-foreground">
              Supports 支援 JPG, JPEG, PNG, PDF, DOCX
            </p>
          </div>
        </Card>
        <input
          ref={fileInputRef}
          type="file"
          accept={ACCEPTED_EXTENSIONS}
          onChange={handleChange}
          className="hidden"
        />
      </div>
    );
  }

  const currentFile = files[0];

  return (
    <div className="flex justify-center">
      <div className="relative w-full max-w-xs overflow-hidden rounded-xl border bg-muted/40">
        {isImageFile(currentFile) ? (
          previewUrl ? (
            // eslint-disable-next-line @next/next/no-img-element -- blob URL preview
            <img
              src={previewUrl}
              alt={currentFile.name}
              className="aspect-square w-full object-cover"
            />
          ) : (
            <div className="aspect-square w-full animate-pulse bg-muted" />
          )
        ) : (
          <div className="flex aspect-square w-full flex-col items-center justify-center gap-2 p-3">
            <FileText className="size-8 text-muted-foreground" />
          </div>
        )}
        <div className="absolute inset-x-0 bottom-0 bg-black/60 px-2 py-1">
          <span className="block truncate text-[11px] text-white">
            {currentFile.name}
          </span>
        </div>
        <Button
          variant="ghost"
          size="icon-sm"
          aria-label={`Remove ${currentFile.name}`}
          className="absolute right-1.5 top-1.5 rounded-full bg-background/80 text-foreground shadow-sm backdrop-blur hover:bg-background hover:text-destructive"
          onClick={removeFile}
        >
          <X />
        </Button>
      </div>
    </div>
  );
}
