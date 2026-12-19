class Capture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.samples = new Float32Array(960)
    this.used = 0
    this.port.onmessage = () => {
      this.done = true
      this.port.postMessage({samples: this.samples.slice(0, this.used), final: true})
    }
  }

  process(inputs) {
    if (this.done) return false
    const mono = inputs[0][0]
    if (!mono) return true
    for (const sample of mono) {
      this.samples[this.used++] = sample
      if (this.used === this.samples.length) {
        this.port.postMessage({samples: this.samples}, [this.samples.buffer])
        this.samples = new Float32Array(960)
        this.used = 0
      }
    }
    return true
  }
}
registerProcessor('cw-capture', Capture)
