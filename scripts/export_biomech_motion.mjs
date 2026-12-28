#!/usr/bin/env node
/**
 * Bundle and run the shared TypeScript biomechanical fingering solver + clip
 * exporter in Node.js (zero browser or GPU needed).
 *
 * Usage:
 *   node scripts/export_biomech_motion.mjs <input.mid> [--out clip.biomech.json] [--fps 60]
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(__dirname, "..");
const ESBUILD = path.join(REPO_ROOT, "web", "node_modules", ".bin", "esbuild");

function parseArgs(argv) {
  let midiPath = "";
  let outPath = "";
  let fps = 60;
  let durationSec = undefined;
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--midi" && argv[i + 1]) {
      midiPath = argv[++i];
    } else if (a === "--out" && argv[i + 1]) {
      outPath = argv[++i];
    } else if (a === "--fps" && argv[i + 1]) {
      fps = Number(argv[++i]);
    } else if (a === "--duration" && argv[i + 1]) {
      durationSec = Number(argv[++i]);
    } else if (!a.startsWith("--") && !midiPath) {
      midiPath = a;
    }
  }
  if (!midiPath) {
    console.error(
      "Usage: node scripts/export_biomech_motion.mjs <input.mid> [--out clip.biomech.json] [--fps 60] [--duration sec]",
    );
    process.exit(2);
  }
  return {
    midiPath: path.resolve(midiPath),
    outPath: outPath ? path.resolve(outPath) : "",
    fps: Number.isFinite(fps) && fps >= 12 ? Math.round(fps) : 60,
    durationSec: Number.isFinite(durationSec) && durationSec > 0 ? durationSec : undefined,
  };
}

const args = parseArgs(process.argv.slice(2));
if (!fs.existsSync(args.midiPath)) {
  console.error(`MIDI file not found: ${args.midiPath}`);
  process.exit(2);
}
if (!fs.existsSync(ESBUILD)) {
  console.error(`esbuild not found at ${ESBUILD}. Run 'cd web && npm ci' first.`);
  process.exit(2);
}

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pc-biomech-"));
const entryPath = path.join(tmpDir, "entry.ts");
const bundlePath = path.join(tmpDir, "runner.mjs");

const midiImport = path.join(REPO_ROOT, "web", "src", "lib", "midi.ts").replaceAll("\\", "/");
const exportImport = path.join(REPO_ROOT, "web", "src", "lib", "biomechExport.ts").replaceAll("\\", "/");

fs.writeFileSync(
  entryPath,
  `import fs from "node:fs";
import { parseMidiArrayBuffer } from ${JSON.stringify(midiImport)};
import { sampleBiomechanicalClip } from ${JSON.stringify(exportImport)};

export function run(midiPath: string, outPath: string, fps: number, durationSec?: number) {
  const raw = fs.readFileSync(midiPath);
  const parsed = parseMidiArrayBuffer(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength));
  const clip = sampleBiomechanicalClip(parsed, { fps, includeFrames: Boolean(outPath), durationSec });
  if (outPath) {
    fs.writeFileSync(outPath, JSON.stringify(clip));
  }
  return clip.metrics;
}
`,
  "utf8",
);

try {
  execFileSync(
    ESBUILD,
    [entryPath, "--bundle", "--platform=node", "--format=esm", `--outfile=${bundlePath}`, "--log-level=warning"],
    { stdio: "inherit" },
  );
  const mod = await import(pathToFileURL(bundlePath).href);
  const m = mod.run(args.midiPath, args.outPath, args.fps, args.durationSec);
  console.log(
    `${path.basename(args.midiPath)}: frames=${m.frameCount} notes=${m.noteCount} pressing=${m.pressingSamples} ` +
      `meanTipErr=${m.meanTipErr} maxTipErr=${m.maxTipErr} ` +
      `backBends=${m.backBends} abdViol=${m.abdViol} tipCross=${m.tipCross} pipCross=${m.pipCross} ` +
      `thumbUnder=${m.thumbUnderCount} maxRoll=${m.maxForearmRollRad} maxWristFlex=${m.maxWristFlexRad} ` +
      `maxKnuckle=${m.maxKnuckleMorph} maxPad=${m.maxPadSquash} maxTorsoX=${m.maxTorsoLeadX} anticipLeapFrames=${m.anticipLeapFrames}`,
  );
  if (args.outPath) {
    const sz = fs.statSync(args.outPath).size;
    console.log(`Wrote ${args.outPath} (${sz} bytes)`);
  }
  if (m.backBends > 0 || m.abdViol > 0 || m.tipCross > 0 || m.pipCross > 0) {
    console.error("HARD BIOMECHANICAL INVARIANT FAILED!");
    process.exitCode = 1;
  }
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}
