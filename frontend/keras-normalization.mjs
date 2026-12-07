// Compatibility layer for the Keras 2.10 fitted per-feature normalization
// stored in the exported ASL model. TF.js 4.22 does not deserialize it natively.
export function registerKerasNormalization(tf) {
  class Normalization extends tf.layers.Layer {
    static className = "Normalization";

    constructor(config) {
      super(config);
      if (
        !Array.isArray(config.axis) || config.axis.length !== 1 ||
        config.axis[0] !== -1 || config.mean != null || config.variance != null ||
        config.invert === true
      ) {
        throw new Error("Unsupported Keras Normalization configuration.");
      }
    }

    build(inputShape) {
      if (inputShape.length !== 2 || !Number.isSafeInteger(inputShape[1]) || inputShape[1] < 1) {
        throw new Error("Expected a two-dimensional feature batch.");
      }
      const shape = [inputShape[1]];
      this.mean = this.addWeight("mean", shape, "float32", tf.initializers.zeros(), undefined, false);
      this.variance = this.addWeight("variance", shape, "float32", tf.initializers.ones(), undefined, false);
      this.addWeight("count", [], "int32", tf.initializers.zeros(), undefined, false);
      this.built = true;
    }

    call(inputs) {
      const input = Array.isArray(inputs) ? inputs[0] : inputs;
      return tf.tidy(() => {
        const std = tf.maximum(this.variance.read().sqrt(), 1e-7);
        return input.sub(this.mean.read()).div(std);
      });
    }

    getConfig() {
      return {...super.getConfig(), axis: [-1], mean: null, variance: null};
    }
  }

  tf.serialization.registerClass(Normalization);
}
