// Render clips with Remotion.  Usage:  node render.mjs <job.json>
//
// job.json: {
//   "publicDir": "/abs/dir/with/base/videos/and/sfx",
//   "browserExecutable": null | "/path/to/chrome-headless-shell",
//   "clips": [{ "props": ClipProps, "out": "/abs/out/clip_01.mp4" }, ...]
// }
import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const jobPath = process.argv[2];
if (!jobPath) {
  console.error("usage: node render.mjs <job.json>");
  process.exit(2);
}
const job = JSON.parse(fs.readFileSync(jobPath, "utf8"));

const serveUrl = await bundle({
  entryPoint: path.join(here, "src", "index.ts"),
  publicDir: job.publicDir,
});

const browserExecutable = job.browserExecutable || null;
for (const [i, clip] of job.clips.entries()) {
  const composition = await selectComposition({
    serveUrl,
    id: "Clip",
    inputProps: clip.props,
    browserExecutable,
  });
  let last = -1;
  await renderMedia({
    composition,
    serveUrl,
    codec: "h264",
    audioCodec: "aac",
    audioBitrate: "192k",
    crf: 18,
    pixelFormat: "yuv420p",
    outputLocation: clip.out,
    inputProps: clip.props,
    browserExecutable,
    concurrency: Math.max(1, Math.min(8, os.cpus().length)),
    onProgress: ({ progress }) => {
      const pct = Math.floor(progress * 100);
      if (pct >= last + 10) {
        last = pct;
        console.log(`[remotion] clip ${i + 1}/${job.clips.length}: ${pct}%`);
      }
    },
  });
  console.log(`[remotion] wrote ${clip.out}`);
}
