const $ = id => document.getElementById(id)
const worker = new Worker(new URL('./worker.mjs', import.meta.url), {type: 'module'})
const canvas = $('scope')
const transcript = $('text')
const history = []
let busy = false, ready = false, mic, context, capture, recording
let samples, cursor, received, elapsed, queue, times, stopping, example
let note = ''

function status(message, error = false) {
  $('status').textContent = message
  $('status').parentElement.classList.toggle('error', error)
}

function controls() {
  for (const id of ['listen', 'sample', 'open']) $(id).disabled = !ready || busy
  $('listen').hidden = busy
  $('stop').hidden = !busy
  $('stop').disabled = stopping || !(capture || recording)
  $('device').disabled = busy
  $('copy').disabled = $('clear').disabled = !transcript.textContent
  $('source').parentElement.classList.toggle('active', busy)
}

function draw() {
  const w = canvas.width = Math.round(canvas.clientWidth * devicePixelRatio)
  const h = canvas.height = Math.round(canvas.clientHeight * devicePixelRatio)
  const ctx = canvas.getContext('2d')
  ctx.fillStyle = '#214541'
  for (let i = 0; i <= 16; i++) ctx.fillRect(Math.floor(w * i / 16), 0, 1, h)
  for (let i = 0; i <= 6; i++) ctx.fillRect(0, Math.floor(h * i / 6), w, 1)
  ctx.fillStyle = '#79edbb'
  const step = w / 320
  ctx.fillRect(0, h / 2, w, devicePixelRatio)
  history.forEach((v, i) => {
    const size = h * Math.min(1, 1.35 * Math.sqrt(v))
    ctx.fillRect((320 - history.length + i) * step, (h-size)/2, Math.max(1,step*.83), size)
  })
}

function meter(block) {
  let power = 0
  for (let i = 0; i < block.length; i += 120) {
    let peak = 0
    for (const x of block.subarray(i, i+120)) {
      peak = Math.max(peak, Math.abs(x))
      power += x*x
    }
    history.push(peak)
  }
  history.splice(0, Math.max(0, history.length - 320))
  draw()
  if (busy && block.length) {
    const db = 10 * Math.log10(power / block.length)
    $('level').firstChild.data = (db < -90 ? '−∞' : Math.round(db)) + ' '
  }
}
new ResizeObserver(draw).observe(canvas)

async function audio(buffer) {
  const decoded = await new OfflineAudioContext(1, 1, 8000).decodeAudioData(buffer)
  return decoded.getChannelData(0)
}

async function devices() {
  const chosen = $('device').value
  const list = await navigator.mediaDevices?.enumerateDevices()
  if (!list) return
  $('device').length = 1
  for (const d of list) {
    if (d.kind === 'audioinput' && d.deviceId && d.deviceId !== 'default') {
      $('device').add(new Option(d.label || 'Microphone ' + $('device').length, d.deviceId))
    }
  }
  $('device').value = chosen
  if ($('device').selectedIndex < 0) $('device').selectedIndex = 0
}

function release() {
  capture?.disconnect()
  capture = null
  mic?.getTracks().forEach(track => track.stop())
  mic = null
  context?.close()
  context = null
}

function finish(message, error = false) {
  release()
  recording = null
  busy = false
  controls()
  status(message, error)
}

function fatal(message) {
  ready = false
  worker.terminate()
  finish(message, true)
  $('reload').hidden = false
}

function begin(name) {
  busy = true
  stopping = false
  samples = cursor = received = elapsed = queue = 0
  times = []
  note = ''
  history.length = 0
  draw()
  $('source').textContent = name
  $('time').textContent = '00:00'
  $('rtf').textContent = '—'
  $('level').firstChild.data = $('latency').firstChild.data = '— '
  if (transcript.textContent) transcript.append('\n')
  controls()
  worker.postMessage({type: 'start'})
}

function send(block, final = false) {
  samples += block.length
  queue++
  meter(block)
  worker.postMessage({type: 'block', samples: block, final}, [block.buffer])
}

function next() {
  if (stopping || cursor >= recording.length) {
    send(new Float32Array(), true)
    return
  }
  const block = recording.slice(cursor, cursor + 960)
  cursor += block.length
  send(block)
}

async function file(input) {
  begin(input ? input.name : 'Sample · 20 WPM')
  status('Opening audio…')
  try {
    recording = input ? await audio(await input.arrayBuffer()) : await example
    if (!recording?.length) throw new Error('No audio')
    controls()
    status('Decoding recording…')
    next()
  } catch {
    finish('Cannot read this file. Try a shorter WAV or MP3 recording.', true)
  }
}

function stop() {
  if (stopping || !busy) return
  stopping = true
  controls()
  status('Finishing the last characters…')
  if (capture) capture.port.postMessage('stop')
}

async function listen() {
  begin('Microphone')
  status('Waiting for microphone access…')
  try {
    const deviceId = $('device').value
    context = new AudioContext({sampleRate: 8000})
    await context.resume()
    await context.audioWorklet.addModule(new URL('./capture.mjs', import.meta.url))
    mic = await navigator.mediaDevices.getUserMedia({audio: {
      ...(deviceId && {deviceId: {exact: deviceId}}),
      channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false
    }})
    devices().catch(() => {})
    capture = new AudioWorkletNode(context, 'cw-capture')
    context.createMediaStreamSource(mic).connect(capture).connect(context.destination)
    capture.port.onmessage = ({data}) => {
      if (data.final) release()
      send(data.samples, !!data.final)
      if (queue > 25 && !stopping) {
        note = 'Receiver fell behind. Try decoding a recording instead.'
        stop()
      }
    }
    capture.onprocessorerror = () => fatal('Audio processing stopped. Please retry.')
    mic.getAudioTracks()[0].onended = stop
    status('Listening · Keep this tab in the foreground.')
    controls()
  } catch (error) {
    finish(error.name === 'NotAllowedError' ? 'Allow microphone access in Chrome and try again.'
      : 'Microphone unavailable. Check the input or open an audio file.', true)
  }
}

function display({emissions, ms, final}) {
  queue--
  if (!final) {
    elapsed += ms
    received = Math.min(received + 960, samples)
    times.push(ms)
    if (times.length > 250) times.shift()
    const p95 = [...times].sort((a,b) => a-b)[Math.ceil(times.length * .95)-1]
    $('latency').firstChild.data = Math.round(p95) + ' '
    $('rtf').textContent = (elapsed * 8 / received).toFixed(2)
    const sec = Math.floor(received / 8000)
    $('time').textContent = [Math.floor(sec/60),sec%60].map(n => String(n).padStart(2,'0')).join(':')
  }
  for (const {text, confidence} of emissions) {
    if (confidence < .7 && text.trim()) {
      const span = document.createElement('span')
      span.className = 'uncertain'
      span.textContent = text
      span.title = 'Low confidence'
      transcript.append(span)
      $('legend').hidden = false
    } else transcript.append(text)
    transcript.scrollTop = transcript.scrollHeight
    $('copy').disabled = $('clear').disabled = false
  }
  if (final) {
    const summary = elapsed * 8 > samples ? 'Slower than real time' : 'Faster than real time'
    finish(note || `${stopping ? 'Stopped' : 'Complete'} · ${summary}`, !!note)
  } else if (recording) next()
}

$('open').onclick = () => $('file').click()
$('file').onchange = event => {
  const input = event.target.files[0]
  if (input && !busy) file(input)
  event.target.value = ''
}
$('sample').onclick = () => file(null)
$('listen').onclick = listen
$('stop').onclick = stop
$('reload').onclick = () => location.reload()
$('clear').onclick = () => {
  transcript.replaceChildren()
  $('legend').hidden = true
  controls()
}
$('copy').onclick = async () => {
  try {
    await navigator.clipboard.writeText(transcript.textContent.trim())
    status('Text copied.')
  } catch { status('Select the text and copy it manually.', true) }
}
window.addEventListener('pagehide', release)
worker.onerror = () => fatal('Could not start the receiver. Check your connection and retry.')
worker.onmessage = ({data}) => {
  if (data.type === 'error') return fatal(data.message)
  if (data.type === 'ready') {
    ready = true
    controls()
    status('Ready · Choose an audio source.')
  } else display(data)
}
example = fetch(new URL('./sample.wav', import.meta.url)).then(r => r.arrayBuffer()).then(audio)
example.then(data => { if (!busy && !samples) meter(data) }).catch(() => {})
devices().catch(() => {})
navigator.mediaDevices?.addEventListener('devicechange', () => devices().catch(() => {}))
worker.postMessage({type: 'load'})
