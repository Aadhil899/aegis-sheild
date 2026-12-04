import test from "node:test";
import assert from "node:assert/strict";
import { fmt, clamp, mmss } from "../../frontend/js/ui.js";

test("fmt formats numbers and shows n/a for missing values", () => {
  assert.equal(fmt(1.23456), "1.23");
  assert.equal(fmt(2, 0), "2");
  assert.equal(fmt(null), "n/a");
  assert.equal(fmt(Number.NaN), "n/a");
});

test("clamp keeps values inside the range", () => {
  assert.equal(clamp(5, 0, 3), 3);
  assert.equal(clamp(-1, 0, 3), 0);
  assert.equal(clamp(2, 0, 3), 2);
});

test("mmss renders minutes and zero-padded seconds, never negative", () => {
  assert.equal(mmss(75), "1:15");
  assert.equal(mmss(5), "0:05");
  assert.equal(mmss(-3), "0:00");
});

import { faceCue } from "../../frontend/js/ui.js";

test("faceCue gives a text reading, so colour is never the only cue", () => {
  assert.equal(faceCue(0.6).level, "suspicious");
  assert.equal(faceCue(-0.6).level, "consistent");
  assert.equal(faceCue(0).level, "unclear");
  assert.equal(faceCue(null).level, "unclear");
  for (const v of [0.6, -0.6, 0, null]) assert.ok(faceCue(v).label.length > 10);
});

test("faceCue boundaries match the overlay thresholds of 0.25", () => {
  assert.equal(faceCue(0.25).level, "unclear");
  assert.equal(faceCue(0.26).level, "suspicious");
  assert.equal(faceCue(-0.25).level, "unclear");
  assert.equal(faceCue(-0.26).level, "consistent");
});
