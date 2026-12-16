/**
 * Zero-sample Web Audio API felt-piano synthesizer and same-origin
 * HTMLMediaElement -> AnalyserNode bridge (React StrictMode safe).
 */

const MIN_PIANO_PITCH = 21; // A0
const MAX_PIANO_PITCH = 108; // C8
const MAX_ACTIVE_VOICES = 24;
const DAMPER_RELEASE_SEC = 0.28;
const VOICE_STEAL_FADE_SEC = 0.035;
const STOP_ALL_FADE_SEC = 0.045;

const PARTIAL_HARMONICS = [
  { n: 1, baseGain: 1.0, velScale: 0.0 },
  { n: 2, baseGain: 0.34, velScale: 0.16 },
  { n: 3, baseGain: 0.11, velScale: 0.12 },
  { n: 4, baseGain: 0.035, velScale: 0.075 },
] as const;

type AudioContextCtor = typeof AudioContext;

function getAudioContextCtor(): AudioContextCtor | null {
  const scope = globalThis as typeof globalThis & {
    AudioContext?: AudioContextCtor;
    webkitAudioContext?: AudioContextCtor;
  };
  return scope.AudioContext ?? scope.webkitAudioContext ?? null;
}

function midiToFrequency(midiPitch: number): number {
  return 440 * Math.pow(2, (midiPitch - 69) / 12);
}

interface ActiveVoice {
  pitch: number;
  keyHeld: boolean;
  pendingSustainRelease: boolean;
  releasing: boolean;
  disposed: boolean;
  voiceGain: GainNode;
  filter: BiquadFilterNode;
  panner: StereoPannerNode | null;
  oscillators: OscillatorNode[];
  hammerSource: AudioBufferSourceNode | null;
  extraNodes: AudioNode[];
  cleanupTimer: ReturnType<typeof setTimeout> | null;
}

/**
 * Intimate felt-piano Web Audio synthesizer with lazy AudioContext creation,
 * 4-partial piano string inharmonicity, velocity-scaled felt hammer transient,
 * warm lowpass filter envelope, stereo pitch panning, sustain pedal, and voice stealing.
 */
export class FeltPianoSynth {
  private ctx: AudioContext | null = null;
  private voiceBus: GainNode | null = null;
  private bodyShelf: BiquadFilterNode | null = null;
  private feltLowpass: BiquadFilterNode | null = null;
  private compressor: DynamicsCompressorNode | null = null;
  private masterGain: GainNode | null = null;
  private hammerNoiseBuffer: AudioBuffer | null = null;

  private readonly activeVoices: ActiveVoice[] = [];
  private sustain = false;

  private ensureAudioGraph(): AudioContext | null {
    if (this.ctx) {
      if (this.ctx.state === "suspended") {
        void this.ctx.resume().catch(() => {});
      }
      return this.ctx;
    }

    const Ctor = getAudioContextCtor();
    if (!Ctor) return null;

    let ctx: AudioContext;
    try {
      ctx = new Ctor();
    } catch {
      return null;
    }

    const voiceBus = ctx.createGain();
    voiceBus.gain.value = 0.72;

    // Subtle wooden soundboard warmth in the low-mid register.
    const bodyShelf = ctx.createBiquadFilter();
    bodyShelf.type = "lowshelf";
    bodyShelf.frequency.value = 230;
    bodyShelf.gain.value = 2.4;

    // Gentle felt high-frequency ceiling for intimate monochrome tone.
    const feltLowpass = ctx.createBiquadFilter();
    feltLowpass.type = "lowpass";
    feltLowpass.frequency.value = 6200;
    feltLowpass.Q.value = 0.55;

    const compressor = ctx.createDynamicsCompressor();
    compressor.threshold.value = -14;
    compressor.knee.value = 18;
    compressor.ratio.value = 4;
    compressor.attack.value = 0.004;
    compressor.release.value = 0.16;

    const masterGain = ctx.createGain();
    masterGain.gain.value = 0.88;

    voiceBus.connect(bodyShelf);
    bodyShelf.connect(feltLowpass);
    feltLowpass.connect(compressor);
    compressor.connect(masterGain);
    masterGain.connect(ctx.destination);

    this.ctx = ctx;
    this.voiceBus = voiceBus;
    this.bodyShelf = bodyShelf;
    this.feltLowpass = feltLowpass;
    this.compressor = compressor;
    this.masterGain = masterGain;
    this.hammerNoiseBuffer = this.createHammerNoiseBuffer(ctx);

    if (ctx.state === "suspended") {
      void ctx.resume().catch(() => {});
    }

    return ctx;
  }

  private createHammerNoiseBuffer(ctx: AudioContext): AudioBuffer {
    const sampleCount = Math.max(128, Math.floor(ctx.sampleRate * 0.036));
    const buffer = ctx.createBuffer(1, sampleCount, ctx.sampleRate);
    const data = buffer.getChannelData(0);

    // Deterministic softly shaped impulse noise for muffled felt-hammer attack.
    let seed = 0x51a7f3;
    let prev = 0;
    for (let i = 0; i < sampleCount; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const white = (seed / 0xffffffff) * 2 - 1;
      // One-pole lowpass smooths harsh white hiss into felt thump.
      prev = prev * 0.68 + white * 0.32;
      const env = Math.sin((i / sampleCount) * Math.PI) * Math.exp((-i / sampleCount) * 4.5);
      data[i] = prev * env;
    }

    return buffer;
  }

  private removeVoice(voice: ActiveVoice): void {
    const idx = this.activeVoices.indexOf(voice);
    if (idx !== -1) {
      this.activeVoices.splice(idx, 1);
    }
  }

  private teardownVoice(voice: ActiveVoice): void {
    if (voice.disposed) return;
    voice.disposed = true;

    if (voice.cleanupTimer !== null) {
      clearTimeout(voice.cleanupTimer);
      voice.cleanupTimer = null;
    }

    this.removeVoice(voice);

    for (const osc of voice.oscillators) {
      try {
        osc.stop();
      } catch {
        // Already stopped
      }
      try {
        osc.disconnect();
      } catch {
        // Already disconnected
      }
    }

    if (voice.hammerSource) {
      try {
        voice.hammerSource.stop();
      } catch {
        // Already stopped
      }
      try {
        voice.hammerSource.disconnect();
      } catch {
        // Already disconnected
      }
    }

    for (const node of voice.extraNodes) {
      try {
        node.disconnect();
      } catch {
        // Already disconnected
      }
    }

    try {
      voice.filter.disconnect();
    } catch {
      // Ignore
    }
    try {
      voice.voiceGain.disconnect();
    } catch {
      // Ignore
    }
    if (voice.panner) {
      try {
        voice.panner.disconnect();
      } catch {
        // Ignore
      }
    }
  }

  private releaseVoice(voice: ActiveVoice, fadeSec: number): void {
    if (voice.disposed || !this.ctx) {
      this.teardownVoice(voice);
      return;
    }

    voice.keyHeld = false;
    voice.pendingSustainRelease = false;
    voice.releasing = true;

    const now = this.ctx.currentTime;
    const safeFade = Math.max(0.015, fadeSec);
    const gainParam = voice.voiceGain.gain;

    try {
      gainParam.cancelScheduledValues(now);
      const currentValue = Math.max(0.0001, gainParam.value);
      gainParam.setValueAtTime(currentValue, now);
      gainParam.exponentialRampToValueAtTime(0.0001, now + safeFade);
    } catch {
      this.teardownVoice(voice);
      return;
    }

    if (voice.cleanupTimer !== null) {
      clearTimeout(voice.cleanupTimer);
    }

    voice.cleanupTimer = setTimeout(() => {
      this.teardownVoice(voice);
    }, Math.ceil((safeFade + 0.04) * 1000));
  }

  private stealVoiceIfNeeded(): void {
    while (this.activeVoices.length >= MAX_ACTIVE_VOICES) {
      // Prefer stealing an already-releasing voice before stealing a held note.
      let victim = this.activeVoices.find((v) => v.releasing);
      if (!victim) {
        victim = this.activeVoices.find((v) => v.pendingSustainRelease);
      }
      if (!victim) {
        victim = this.activeVoices[0];
      }
      if (!victim) break;
      this.removeVoice(victim);
      this.releaseVoice(victim, VOICE_STEAL_FADE_SEC);
    }
  }

  /**
   * Trigger a felt-piano note at `midiPitch` (clamped 21..108) with normalized `velocity` (0..1).
   */
  noteOn(midiPitch: number, velocity = 0.78): void {
    const ctx = this.ensureAudioGraph();
    if (!ctx || !this.voiceBus) return;

    const pitch = Math.max(
      MIN_PIANO_PITCH,
      Math.min(MAX_PIANO_PITCH, Math.round(midiPitch)),
    );
    const rawVel = Number.isFinite(velocity) ? velocity : 0.78;
    const vel = Math.max(0.05, Math.min(1, rawVel > 1 ? rawVel / 127 : rawVel));

    // Softly damp an earlier active voice on the exact same pitch when re-struck.
    for (let i = this.activeVoices.length - 1; i >= 0; i--) {
      const existing = this.activeVoices[i];
      if (existing.pitch === pitch && !existing.releasing) {
        this.releaseVoice(existing, 0.045);
      }
    }

    this.stealVoiceIfNeeded();

    const now = ctx.currentTime;
    const f0 = midiToFrequency(pitch);
    const pitchNorm = (pitch - MIN_PIANO_PITCH) / (MAX_PIANO_PITCH - MIN_PIANO_PITCH);

    // Subtle acoustic string stiffness / inharmonicity centered around B ~ 0.00025.
    const inharmonicityB = 0.00018 + 0.00024 * pitchNorm * pitchNorm;

    // Bass strings ring longer than high treble strings.
    const decaySec = 5.4 - 3.9 * Math.pow(pitchNorm, 0.75);
    const peakGain = 0.24 * Math.pow(vel, 1.32);

    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.Q.value = 0.85;

    const brightCutoff = Math.min(
      ctx.sampleRate * 0.42,
      Math.max(420, f0 * (2.5 + 5.2 * vel) + 320 * vel),
    );
    const warmCutoff = Math.min(
      brightCutoff,
      Math.max(260, f0 * (1.3 + 1.15 * vel) + 170),
    );
    const filterDecaySec = 0.18 + 0.28 * (1 - pitchNorm);

    filter.frequency.setValueAtTime(brightCutoff, now);
    filter.frequency.exponentialRampToValueAtTime(
      Math.max(120, warmCutoff),
      now + filterDecaySec,
    );

    const voiceGain = ctx.createGain();
    voiceGain.gain.setValueAtTime(0.0001, now);
    voiceGain.gain.linearRampToValueAtTime(peakGain, now + 0.006);
    voiceGain.gain.exponentialRampToValueAtTime(0.0006, now + decaySec);

    let panner: StereoPannerNode | null = null;
    if (typeof ctx.createStereoPanner === "function") {
      panner = ctx.createStereoPanner();
      panner.pan.value = -0.45 + 0.9 * pitchNorm;
      filter.connect(voiceGain);
      voiceGain.connect(panner);
      panner.connect(this.voiceBus);
    } else {
      filter.connect(voiceGain);
      voiceGain.connect(this.voiceBus);
    }

    const nyquistLimit = ctx.sampleRate * 0.45;
    const oscillators: OscillatorNode[] = [];
    const extraNodes: AudioNode[] = [];

    for (const partial of PARTIAL_HARMONICS) {
      const partialFreq =
        partial.n * f0 * Math.sqrt(1 + inharmonicityB * partial.n * partial.n);
      if (partialFreq >= nyquistLimit) continue;

      const osc = ctx.createOscillator();
      osc.type = "sine";
      osc.frequency.setValueAtTime(partialFreq, now);

      const partialGain = ctx.createGain();
      const level = partial.baseGain + partial.velScale * vel;

      // Upper partials damp faster under felt than the fundamental.
      if (partial.n === 1) {
        partialGain.gain.setValueAtTime(level, now);
      } else {
        const partialDecay = Math.max(
          0.16,
          decaySec / (1 + (partial.n - 1) * 0.72),
        );
        partialGain.gain.setValueAtTime(level, now);
        partialGain.gain.exponentialRampToValueAtTime(
          Math.max(0.0001, level * 0.08),
          now + partialDecay,
        );
      }

      osc.connect(partialGain);
      partialGain.connect(filter);
      osc.start(now);

      oscillators.push(osc);
      extraNodes.push(partialGain);
    }

    // Subtle velocity-scaled felt hammer thump on attack.
    let hammerSource: AudioBufferSourceNode | null = null;
    if (this.hammerNoiseBuffer) {
      hammerSource = ctx.createBufferSource();
      hammerSource.buffer = this.hammerNoiseBuffer;

      const hammerFilter = ctx.createBiquadFilter();
      hammerFilter.type = "bandpass";
      hammerFilter.frequency.value = Math.min(2600, 380 + f0 * 1.35);
      hammerFilter.Q.value = 1.1;

      const hammerGain = ctx.createGain();
      const hammerLevel = 0.085 * vel * vel;
      hammerGain.gain.setValueAtTime(Math.max(0.0001, hammerLevel), now);
      hammerGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.026);

      hammerSource.connect(hammerFilter);
      hammerFilter.connect(hammerGain);
      hammerGain.connect(voiceGain);
      hammerSource.start(now);

      extraNodes.push(hammerFilter, hammerGain);
    }

    const voice: ActiveVoice = {
      pitch,
      keyHeld: true,
      pendingSustainRelease: false,
      releasing: false,
      disposed: false,
      voiceGain,
      filter,
      panner,
      oscillators,
      hammerSource,
      extraNodes,
      cleanupTimer: null,
    };

    voice.cleanupTimer = setTimeout(() => {
      this.teardownVoice(voice);
    }, Math.ceil((decaySec + 0.08) * 1000));

    this.activeVoices.push(voice);
  }

  /**
   * Release the key for `midiPitch`. Applies smooth damper release when sustain is off,
   * or defers release until `setSustain(false)` when sustain is active.
   */
  noteOff(midiPitch: number): void {
    const pitch = Math.max(
      MIN_PIANO_PITCH,
      Math.min(MAX_PIANO_PITCH, Math.round(midiPitch)),
    );

    for (let i = this.activeVoices.length - 1; i >= 0; i--) {
      const voice = this.activeVoices[i];
      if (voice.pitch !== pitch || !voice.keyHeld) continue;

      voice.keyHeld = false;
      if (this.sustain) {
        voice.pendingSustainRelease = true;
      } else {
        this.releaseVoice(voice, DAMPER_RELEASE_SEC);
      }
    }
  }

  /**
   * Engage or release the sustain pedal.
   */
  setSustain(active: boolean): void {
    const next = Boolean(active);
    if (this.sustain === next) return;
    this.sustain = next;

    if (!this.sustain) {
      for (let i = this.activeVoices.length - 1; i >= 0; i--) {
        const voice = this.activeVoices[i];
        if (voice.pendingSustainRelease) {
          this.releaseVoice(voice, DAMPER_RELEASE_SEC);
        }
      }
    }
  }

  /**
   * Smoothly silence all currently sounding voices.
   */
  stopAll(): void {
    const snapshot = [...this.activeVoices];
    for (const voice of snapshot) {
      this.releaseVoice(voice, STOP_ALL_FADE_SEC);
    }
  }

  /**
   * Stop all voices and close the underlying AudioContext.
   */
  dispose(): void {
    const snapshot = [...this.activeVoices];
    for (const voice of snapshot) {
      this.teardownVoice(voice);
    }
    this.sustain = false;

    const nodes: Array<AudioNode | null> = [
      this.voiceBus,
      this.bodyShelf,
      this.feltLowpass,
      this.compressor,
      this.masterGain,
    ];
    for (const node of nodes) {
      if (!node) continue;
      try {
        node.disconnect();
      } catch {
        // Ignore
      }
    }

    const ctx = this.ctx;
    this.ctx = null;
    this.voiceBus = null;
    this.bodyShelf = null;
    this.feltLowpass = null;
    this.compressor = null;
    this.masterGain = null;
    this.hammerNoiseBuffer = null;

    if (ctx) {
      void ctx.close().catch(() => {});
    }
  }
}

export interface MediaAnalyserHandle {
  analyser: AnalyserNode;
  getTimeDomain: () => Float32Array;
  getEnergy: () => number;
  resume: () => Promise<void>;
  disconnect: () => void;
}

interface InternalAnalyserState {
  handle: MediaAnalyserHandle;
  connectAnalyser: () => void;
}

const mediaAnalyserCache = new WeakMap<HTMLMediaElement, InternalAnalyserState>();

/**
 * Safely attach a Web Audio `MediaElementAudioSourceNode -> AnalyserNode -> destination`
 * chain to a same-origin `<audio>` / `<video>` element.
 *
 * Uses a module-level `WeakMap` so React StrictMode double-mounts never throw
 * `InvalidStateError: HTMLMediaElement already connected`.
 * Returns `null` cleanly if Web Audio is unavailable.
 */
export function attachMediaAnalyser(
  mediaEl: HTMLMediaElement,
): MediaAnalyserHandle | null {
  if (!mediaEl) return null;

  const existing = mediaAnalyserCache.get(mediaEl);
  if (existing) {
    existing.connectAnalyser();
    return existing.handle;
  }

  const Ctor = getAudioContextCtor();
  if (!Ctor) return null;

  let ctx: AudioContext;
  let source: MediaElementAudioSourceNode;
  let analyser: AnalyserNode;

  try {
    ctx = new Ctor();
    source = ctx.createMediaElementSource(mediaEl);
    analyser = ctx.createAnalyser();
  } catch {
    return null;
  }

  analyser.fftSize = 512;
  analyser.smoothingTimeConstant = 0.82;

  let analyserConnected = false;

  const connectAnalyser = (): void => {
    if (analyserConnected) return;
    try {
      source.disconnect();
    } catch {
      // Not previously connected
    }
    try {
      analyser.disconnect();
    } catch {
      // Not previously connected
    }
    source.connect(analyser);
    analyser.connect(ctx.destination);
    analyserConnected = true;
  };

  const bypassAnalyser = (): void => {
    if (!analyserConnected) return;
    try {
      source.disconnect();
    } catch {
      // Ignore
    }
    try {
      analyser.disconnect();
    } catch {
      // Ignore
    }
    // Keep the bound HTMLMediaElement routed to destination so playback never mutes.
    source.connect(ctx.destination);
    analyserConnected = false;
  };

  connectAnalyser();

  const timeDomainBuffer = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));

  const resume = async (): Promise<void> => {
    if (ctx.state === "suspended") {
      try {
        await ctx.resume();
      } catch {
        // Ignore autoplay rejection until next user gesture.
      }
    }
  };

  // Automatically resume suspended context when the user starts media playback.
  mediaEl.addEventListener("play", () => {
    void resume();
  });

  const handle: MediaAnalyserHandle = {
    analyser,
    getTimeDomain: (): Float32Array => {
      analyser.getFloatTimeDomainData(timeDomainBuffer);
      return timeDomainBuffer;
    },
    getEnergy: (): number => {
      analyser.getFloatTimeDomainData(timeDomainBuffer);
      let sumSq = 0;
      const len = timeDomainBuffer.length;
      for (let i = 0; i < len; i++) {
        const sample = timeDomainBuffer[i];
        sumSq += sample * sample;
      }
      const rms = Math.sqrt(sumSq / len);
      return Math.min(1, rms * 2.8);
    },
    resume,
    disconnect: (): void => {
      bypassAnalyser();
    },
  };

  mediaAnalyserCache.set(mediaEl, { handle, connectAnalyser });
  return handle;
}
