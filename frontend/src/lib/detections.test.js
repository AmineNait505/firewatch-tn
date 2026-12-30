import assert from "node:assert/strict";
import test from "node:test";
import { classInfo, formatMs, formatPercent, labelTop, verdict } from "./detections.js";

test("verdict names what was detected", () => {
  assert.equal(verdict([]), "Rien à signaler");
  assert.equal(verdict([{ class_name: "smoke" }]), "Fumée détectée");
  assert.equal(verdict([{ class_name: "fire" }]), "Flammes détectées");
  assert.equal(
    verdict([{ class_name: "fire" }, { class_name: "smoke" }]),
    "Fumée et flammes détectées",
  );
});

test("numbers are formatted for display", () => {
  assert.equal(formatPercent(0.876), "88 %");
  assert.equal(formatMs(3.14), "3,1 ms");
  assert.equal(formatMs(48.6), "49 ms");
  assert.equal(formatMs(null), "–");
});

test("label stays inside the image", () => {
  assert.equal(labelTop(100, 20), 80);
  assert.equal(labelTop(5, 20), 5);
});

test("a label never hides another one", () => {
  const placed = [{ x: 0, y: 80, width: 50 }];
  assert.equal(labelTop(100, 20, 10, 50, placed), 100);
  assert.equal(labelTop(100, 20, 60, 50, placed), 80);
  placed.push({ x: 0, y: 100, width: 50 });
  assert.equal(labelTop(105, 20, 10, 50, placed), 120);
});

test("smoke and fire have different colours", () => {
  assert.notEqual(classInfo("smoke").color, classInfo("fire").color);
});
