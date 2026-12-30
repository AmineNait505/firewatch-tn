// Pure helpers (no DOM), tested with `npm test`.

export const CLASSES = {
  smoke: { label: "Fumée", color: "#a9c9de" },
  fire: { label: "Flamme", color: "#ff6a2b" },
};

export function classInfo(name) {
  return CLASSES[name] ?? { label: name, color: "#f5d90a" };
}

export function formatPercent(value) {
  return `${Math.round(value * 100)} %`;
}

export function formatMs(value) {
  if (value == null) return "–";
  return `${value < 10 ? value.toFixed(1).replace(".", ",") : Math.round(value)} ms`;
}

/** Sentence shown to the operator. */
export function verdict(detections) {
  const names = new Set(detections.map((d) => d.class_name));
  if (names.has("fire") && names.has("smoke")) return "Fumée et flammes détectées";
  if (names.has("fire")) return "Flammes détectées";
  if (names.has("smoke")) return "Fumée détectée";
  return "Rien à signaler";
}

/**
 * Label position: above the box, or inside it when the box touches the top of the image.
 * It moves down while it would hide a label already placed (`placed`: {x, y, width}).
 */
export function labelTop(boxTop, height, x = 0, width = 0, placed = []) {
  let y = boxTop >= height ? boxTop - height : boxTop;
  const hides = (p) => x < p.x + p.width && p.x < x + width && Math.abs(y - p.y) < height;
  for (let hidden = placed.find(hides); hidden; hidden = placed.find(hides)) {
    y = hidden.y + height;
  }
  return y;
}
