import { useEffect, useRef } from "react";
import { classInfo, formatPercent, labelTop, verdict } from "../lib/detections.js";

/** Draws the image, then one coloured box per detection. `source` = ImageBitmap or canvas. */
export default function BoundingBoxCanvas({ source, detections }) {
  const ref = useRef(null);

  useEffect(() => {
    const canvas = ref.current;
    // The canvas keeps the size of the original image, so the API boxes (in original pixels)
    // are drawn without any conversion. CSS scales the whole canvas to the screen.
    canvas.width = source.width;
    canvas.height = source.height;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(source, 0, 0);

    const fontSize = Math.max(12, source.width / 45);
    const labelHeight = fontSize * 1.4;
    ctx.lineWidth = Math.max(2, source.width / 320);
    ctx.font = `600 ${fontSize}px Barlow, sans-serif`;
    ctx.textBaseline = "middle";
    const placed = [];
    for (const { class_name, confidence, bbox } of detections) {
      const { label, color } = classInfo(class_name);
      ctx.strokeStyle = color;
      ctx.strokeRect(bbox.x1, bbox.y1, bbox.x2 - bbox.x1, bbox.y2 - bbox.y1);
      const text = `${label} ${formatPercent(confidence)}`;
      const width = ctx.measureText(text).width + fontSize * 0.8;
      const x = Math.max(0, Math.min(bbox.x1, source.width - width));
      const y = labelTop(bbox.y1, labelHeight, x, width, placed);
      placed.push({ x, y, width });
      ctx.fillStyle = color;
      ctx.fillRect(x, y, width, labelHeight);
      ctx.fillStyle = "#0f1f1a";
      ctx.fillText(text, x + fontSize * 0.4, y + labelHeight / 2);
    }
  }, [source, detections]);

  return (
    <canvas
      ref={ref}
      role="img"
      aria-label={`Image analysée : ${verdict(detections)}`}
      className="absolute inset-0 size-full object-contain"
    />
  );
}
