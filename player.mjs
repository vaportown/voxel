import { rate } from "./singer.mjs";
import { createVoice } from "./voice.mjs";

class Player extends AudioWorkletProcessor {
  constructor({ processorOptions: { line, voice, contour } }) {
    super();
    if (sampleRate !== rate)
      throw Error("The audio device needs a 24 kHz context");
    this.singer = createVoice(line, voice, contour);
    this.port.onmessage = ({ data }) => {
      if (data === null) this.stopped = true;
      else this.singer.set(data);
    };
  }
  process(inputs, outputs) {
    if (this.stopped) return false;
    this.singer.read(outputs[0][0]);
    const end = this.singer.position === this.singer.frames;
    if (end || this.singer.position % 1024 === 0)
      this.port.postMessage(this.singer.position);
    return !end;
  }
}
registerProcessor("voxel", Player);
