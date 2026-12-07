const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {test} = require("node:test");
const tf = require("@tensorflow/tfjs");

test("the actual ASL browser artifact deserializes and evaluates finite A–Z probabilities", async (t) => {
  const {registerKerasNormalization} = await import("../keras-normalization.mjs");
  registerKerasNormalization(tf);
  const artifactDir = path.resolve(__dirname, "../models/asl_tfjs");
  const {modelTopology, weightsManifest} = JSON.parse(fs.readFileSync(path.join(artifactDir, "model.json")));
  const weightSpecs = weightsManifest.flatMap(group => group.weights);
  const weights = Buffer.concat(weightsManifest.flatMap(group =>
    group.paths.map(shard => fs.readFileSync(path.join(artifactDir, shard)))));
  const weightData = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
  const model = await tf.loadLayersModel(tf.io.fromMemory({modelTopology, weightSpecs, weightData}));
  t.after(() => model.dispose());

  const labels = JSON.parse(fs.readFileSync(path.resolve(__dirname, "../../models/labels.json")));
  assert.deepEqual(labels, [..."ABCDEFGHIJKLMNOPQRSTUVWXYZ"]);
  assert.equal(model.inputs[0].shape.at(-1), 63);
  assert.equal(model.outputs[0].shape.at(-1), labels.length);
  const samples = [Array(63).fill(0), Array.from({length: 63}, (_, index) => Math.sin(index / 5))];
  const input = tf.tensor2d(samples);
  const normalizer = model.getLayer("feature_normalizer");
  const normalized = normalizer.apply(input);
  const output = model.predict(input);
  t.after(() => {input.dispose(); normalized.dispose(); output.dispose();});

  // Verify the fitted stats were actually loaded, not silently replaced with
  // zero/one defaults. Compute the Keras formula separately from raw weights.
  const decoded = tf.io.decodeWeights(weightData, weightSpecs);
  t.after(() => Object.values(decoded).forEach(tensor => tensor.dispose()));
  const mean = decoded["feature_normalizer/mean"].dataSync();
  const variance = decoded["feature_normalizer/variance"].dataSync();
  assert.ok(mean.some(value => value !== 0));
  (await normalized.array()).forEach((row, rowIndex) => row.forEach((value, index) => {
    const expected = (samples[rowIndex][index] - mean[index]) / Math.max(Math.sqrt(variance[index]), 1e-7);
    assert.ok(Math.abs(value - expected) < 2e-5 * Math.max(Math.abs(expected), 1), `${rowIndex}:${index}`);
  }));
  for (const probabilities of await output.array()) {
    assert.ok(probabilities.every(value => Number.isFinite(value) && value >= 0 && value <= 1));
    assert.ok(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-5);
  }
});
