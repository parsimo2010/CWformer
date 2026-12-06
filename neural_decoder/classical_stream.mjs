import {createInterface} from "node:readline";
import {pathToFileURL} from "node:url";

const {CWDecoder} = await import(pathToFileURL(process.argv[2]));
let decoder;
for await (const line of createInterface({input: process.stdin, crlfDelay: Infinity})) {
  try {
    const request = JSON.parse(line);
    if (request.start) decoder = new CWDecoder(request.start);
    if (request.pcm) {
      const bytes = Buffer.from(request.pcm, "base64");
      const audio = Float32Array.from({length: bytes.length / 4}, (_, i) => bytes.readFloatLE(i * 4));
      decoder.push(audio);
    }
    const result = request.finish ? decoder.finish().text : null;
    process.stdout.write(JSON.stringify({text: result}) + "\n");
  } catch (e) {
    process.stdout.write(JSON.stringify({error: e.message}) + "\n");
    break;
  }
}
