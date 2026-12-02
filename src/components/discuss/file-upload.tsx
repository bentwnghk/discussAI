"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Camera, FileText, Upload, X } from "lucide-react";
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
  // Object URLs for image previews, index-aligned with `files`.
  const [previewUrls, setPreviewUrls] = useState<(string | null)[]>([]);
  const previewUrlsRef = useRef(previewUrls);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const cameraInputRef = useRef<HTMLInputElement>(null);

  // Keep the ref in sync so the unmount cleanup revokes the latest URLs.
  useEffect(() => {
    previewUrlsRef.current = previewUrls;
  }, [previewUrls]);

  // Revoke any remaining object URLs when the component unmounts.
  useEffect(() => {
    return () => {
      previewUrlsRef.current.forEach((url) => {
        if (url) URL.revokeObjectURL(url);
      });
    };
  }, []);

  const addFiles = useCallback(
    (incoming: FileList | File[]) => {
      const accepted = Array.from(incoming).filter((f) => {
        const ext = `.${f.name.split(".").pop()?.toLowerCase() ?? ""}`;
        return (
          ACCEPTED_TYPES.includes(f.type) ||
          [".jpg", ".jpeg", ".png", ".pdf", ".docx"].includes(ext)
        );
      });
      if (accepted.length === 0) return;
      // Mint preview URLs for images as the files are added, keeping the
      // array index-aligned with `files`.
      const urls = accepted.map((f) =>
        isImageFile(f) ? URL.createObjectURL(f) : null
      );
      setPreviewUrls((prev) =>
        files.length === 0 ? urls : [...prev, ...urls]
      );
      onFilesChange([...files, ...accepted]);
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

  const removeFile = useCallback(
    (index: number) => {
      const url = previewUrls[index];
      if (url) URL.revokeObjectURL(url);
      setPreviewUrls((prev) => prev.filter((_, i) => i !== index));
      onFilesChange(files.filter((_, i) => i !== index));
    },
    [files, previewUrls, onFilesChange]
  );

  const hiddenInputs = (
    <>
      <input
        ref={fileInputRef}
        type="file"
        multiple
        accept={ACCEPTED_EXTENSIONS}
        onChange={handleChange}
        className="hidden"
      />
      <input
        ref={cameraInputRef}
        type="file"
        accept="image/jpeg,image/png"
        capture="environment"
        onChange={handleChange}
        className="hidden"
      />
    </>
  );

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
          <div className="space-y-3">
            <div className="text-4xl">📸</div>
            <p className="text-sm text-muted-foreground">
              Drag & drop files here, or click to browse
            </p>
            <p className="text-xs text-muted-foreground">
              Supports JPG, JPEG, PNG, PDF, DOCX
            </p>
            <div className="flex flex-wrap justify-center gap-2 pt-1">
              <Button
                variant="outline"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  fileInputRef.current?.click();
                }}
              >
                <Upload data-icon="inline-start" />
                Upload File
              </Button>
              <Button
                variant="outline"
                size="sm"
                onClick={(e) => {
                  e.stopPropagation();
                  cameraInputRef.current?.click();
                }}
              >
                <Camera data-icon="inline-start" />
                Take Photo
              </Button>
            </div>
          </div>
        </Card>
        {hiddenInputs}
      </div>
    );
  }

  return (
    <div className="space-y-3">
      <div
        className={`rounded-xl border-2 border-dashed p-2 transition-colors ${
          isDragging ? "border-primary bg-primary/5" : "border-transparent"
        }`}
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
      >
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
          {files.map((file, index) => {
            const isImage = isImageFile(file);
            const url = isImage ? previewUrls[index] ?? null : null;
            return (
              <div
                key={`${file.name}-${index}`}
                className="relative overflow-hidden rounded-xl border bg-muted/40"
              >
                {isImage ? (
                  url ? (
                    // eslint-disable-next-line @next/next/no-img-element -- blob URL preview
                    <img
                      src={url}
                      alt={file.name}
                      className="aspect-square w-full object-cover"
                    />
                  ) : (
                    <div className="aspect-square w-full animate-pulse bg-muted" />
                  )
                ) : (
                  <div className="flex aspect-square w-full flex-col items-center justify-center gap-2 p-3 text-center">
                    <FileText className="size-8 text-muted-foreground" />
                    <span className="line-clamp-2 break-all text-[11px] leading-tight text-muted-foreground">
                      {file.name}
                    </span>
                  </div>
                )}
                {isImage && (
                  <div className="absolute inset-x-0 bottom-0 bg-black/60 px-2 py-1">
                    <span className="block truncate text-[11px] text-white">
                      {file.name}
                    </span>
                  </div>
                )}
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label={`Remove ${file.name}`}
                  className="absolute right-1.5 top-1.5 rounded-full bg-background/80 text-foreground shadow-sm backdrop-blur hover:bg-background hover:text-destructive"
                  onClick={() => removeFile(index)}
                >
                  <X />
                </Button>
              </div>
            );
          })}
        </div>
      </div>

      <div className="flex flex-wrap gap-2">
        <Button
          variant="outline"
          size="sm"
          onClick={() => fileInputRef.current?.click()}
        >
          <Upload data-icon="inline-start" />
          Upload New File
        </Button>
        <Button
          variant="outline"
          size="sm"
          onClick={() => cameraInputRef.current?.click()}
        >
          <Camera data-icon="inline-start" />
          Take New Photo
        </Button>
      </div>

      {hiddenInputs}
    </div>
  );
}
