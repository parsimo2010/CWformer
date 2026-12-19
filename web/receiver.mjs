import * as ort from './vendor/ort.wasm.min.mjs'

ort.env.wasm.numThreads = 1
ort.env.wasm.wasmPaths = new URL('./vendor/', import.meta.url).href

async function asset(path) {
  const response = await fetch(new URL(path, import.meta.url))
  if (!response.ok) throw new Error(`Could not load ${path} (HTTP ${response.status})`)
  return response
}

export async function loadModel() {
  const [config, bytes, weights] = await Promise.all([
    asset('receiver.json').then(r => r.json()),
    asset('initial.bin').then(r => r.arrayBuffer()),
    asset('int8.onnx').then(r => r.arrayBuffer())
  ])
  const session = await ort.InferenceSession.create(weights, {executionProviders: ['wasm']})
  let offset = 0
  const initial = {}
  for (const [name, dims] of Object.entries(config.state)) {
    const length = dims.reduce((a, b) => a * b)
    initial[name] = new ort.Tensor('float32', new Float32Array(bytes, offset, length), dims)
    offset += length * 4
  }
  return {session, initial, tokens: config.tokens}
}

export class Receiver {
  constructor(model) {
    this.model = model
    this.state = {...model.initial}
    // 160 ms startup minus 12 seeded hops plus half the centered FFT.
    this.buffer = new Float32Array(576)
    this.leading = true
    this.last = 0
    this.finished = false
  }

  async feed(samples, final = false) {
    if (this.finished) throw new Error('Stream already ended')
    this.finished = final
    const {session, tokens} = this.model
    // Add 320 ms silence and close the final centered window only once.
    const data = new Float32Array(this.buffer.length + samples.length + (final ? 2816 : 0))
    data.set(this.buffer)
    data.set(samples, this.buffer.length)
    const emissions = []
    let start = 0
    while (data.length - start >= (final ? 512 : 1392)) {
      const window = new Float32Array(1392)
      window.set(data.subarray(start, start + window.length))
      const out = await session.run({...this.state, audio: new ort.Tensor('float32', window, [1392])})
      for (const key of Object.keys(this.state)) this.state[key] = out['next_' + key]
      const scores = out.scores.data
      // Ignore padded frames beyond the last stride-2 output.
      const frames = Math.min(6, Math.floor((data.length - start - 512) / 160) + 1)
      for (let t = 0; t < frames; t++) {
        const base = t * tokens.length
        let best = 0
        for (let i = 1; i < tokens.length; i++) {
          if (scores[base + i] > scores[base + best]) best = i
        }
        if (best && best !== this.last && (!this.leading || tokens[best].trim())) {
          emissions.push({text: tokens[best], confidence: Math.exp(scores[base + best])})
          this.leading = false
        }
        this.last = best
      }
      start += 960
    }
    this.buffer = data.slice(start)
    return emissions
  }
}
