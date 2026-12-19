import {loadModel, Receiver} from './receiver.mjs'

let model, stream
async function handle({data}) {
  switch (data.type) {
    case 'load':
      model = await loadModel()
      await new Receiver(model).feed(new Float32Array(960))
      postMessage({type: 'ready'})
      break
    case 'start':
      stream = new Receiver(model)
      break
    case 'block': {
      const start = performance.now()
      const emissions = await stream.feed(data.samples, data.final)
      postMessage({type: 'result', emissions, ms: performance.now() - start, final: data.final})
      if (data.final) stream = null
      break
    }
  }
}

// Async inference must finish before the next block reads the stream state.
let pending = Promise.resolve()
onmessage = event => {
  pending = pending.then(() => handle(event)).catch(error => {
    postMessage({type: 'error', message: error.message})
  })
}
