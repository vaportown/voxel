// The worklet only copies mono PCM. One a-rate parameter puts both
// edges on the context clock, including in an offline render.
class VoxelMono extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      {
        name: "gate",
        defaultValue: 0,
        minValue: -1,
        maxValue: 1,
        automationRate: "a-rate",
      },
    ];
  }

  constructor({ processorOptions }) {
    super();
    this.pcm = processorOptions.pcm;
    this.index = 0;
  }

  process(inputs, outputs, { gate }) {
    const channel = outputs[0][0];
    const pcm = this.pcm;
    if (!pcm) return false;
    for (let i = 0; i < channel.length; i++) {
      const state = gate.length === 1 ? gate[0] : gate[i];
      if (state < 0) break;
      if (state > 0 && this.index < pcm.length) channel[i] = pcm[this.index++];
    }
    if (this.index === pcm.length || gate[gate.length - 1] < 0) {
      this.pcm = null;
      this.port.postMessage("ended");
      return false;
    }
    return true;
  }
}

registerProcessor("voxel-mono", VoxelMono);
