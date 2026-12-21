/**
 * Zero-dependency browser microphone recorder that outputs standard 16kHz 16-bit mono PCM WAV.
 *
 * Why: Chrome's `webkitSpeechRecognition` depends on Google's cloud speech servers (blocked/unreliable
 * in Mainland China). Recording clean 16kHz PCM WAV directly in the browser and uploading to our
 * backend `/api/.../asr` endpoint works reliably in Chrome, Edge, Safari, and Firefox everywhere,
 * with zero ffmpeg dependency on the server.
 */

export interface RecordedWavResult {
  blob: Blob;
  durationSec: number;
  peakLevel: number;
}

export interface WavRecorderHandle {
  stop: () => Promise<RecordedWavResult>;
  cancel: () => void;
}

function downsampleTo16k(input: Float32Array, inputSampleRate: number, targetSampleRate = 16000): Float32Array {
  if (inputSampleRate === targetSampleRate) return input;
  const ratio = inputSampleRate / targetSampleRate;
  const outputLength = Math.max(1, Math.round(input.length / ratio));
  const output = new Float32Array(outputLength);
  for (let i = 0; i < outputLength; i++) {
    const srcIdx = i * ratio;
    const idx0 = Math.floor(srcIdx);
    const idx1 = Math.min(idx0 + 1, input.length - 1);
    const frac = srcIdx - idx0;
    output[i] = input[idx0] * (1 - frac) + input[idx1] * frac;
  }
  return output;
}

function encodePcm16Wav(samples: Float32Array, sampleRate = 16000): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, 'RIFF');
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, 'WAVE');
  writeStr(12, 'fmt ');
  view.setUint32(16, 16, true); // PCM fmt chunk size
  view.setUint16(20, 1, true); // AudioFormat = PCM
  view.setUint16(22, 1, true); // NumChannels = 1 (mono)
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true); // ByteRate = sampleRate * 1 * 16/8
  view.setUint16(32, 2, true); // BlockAlign = 1 * 16/8
  view.setUint16(34, 16, true); // BitsPerSample = 16
  writeStr(36, 'data');
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }

  return new Blob([buffer], { type: 'audio/wav' });
}

export function formatMicError(err: any): string {
  const name = String(err?.name || '');
  if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
    return '未获得麦克风权限：请点击浏览器地址栏左侧图标，允许本页面使用麦克风后重试。';
  }
  if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
    return '未检测到可用的麦克风设备，请检查耳机或电脑麦克风连接。';
  }
  if (name === 'NotReadableError') {
    return '麦克风正被其他软件占用，请关闭占用麦克风的应用后重试。';
  }
  if (typeof window !== 'undefined' && !window.isSecureContext && window.location.hostname !== 'localhost' && window.location.hostname !== '127.0.0.1') {
    return '浏览器限制非 HTTPS 域名访问麦克风，请通过 localhost/127.0.0.1 或 HTTPS 链接打开面试间。';
  }
  return err?.message || '无法启动麦克风录音，请检查浏览器权限或改用文字输入。';
}

export async function startWavMicRecording(options?: {
  onLevel?: (level0to100: number) => void;
}): Promise<WavRecorderHandle> {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('当前浏览器环境不支持麦克风录音，请使用 Chrome / Edge 浏览器或直接打字作答。');
  }

  let stream: MediaStream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    throw new Error(formatMicError(err));
  }

  const AudioCtx = window.AudioContext || (window as any).webkitAudioContext;
  const audioCtx: AudioContext = new AudioCtx();
  if (audioCtx.state === 'suspended') {
    await audioCtx.resume();
  }

  const source = audioCtx.createMediaStreamSource(stream);
  const processor = audioCtx.createScriptProcessor(4096, 1, 1);
  // Route through zero-gain node so ScriptProcessor runs without speaker echo
  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;

  const chunks: Float32Array[] = [];
  let totalFrames = 0;
  let peakLevel = 0;
  let closed = false;
  const startedAt = Date.now();

  processor.onaudioprocess = (ev: AudioProcessingEvent) => {
    if (closed) return;
    const chan = ev.inputBuffer.getChannelData(0);
    const copy = new Float32Array(chan.length);
    copy.set(chan);
    chunks.push(copy);
    totalFrames += copy.length;

    // Compute live RMS level (0..100) for real-time mic feedback bar
    let sumSq = 0;
    for (let i = 0; i < copy.length; i++) {
      const v = copy[i];
      sumSq += v * v;
      const absV = Math.abs(v);
      if (absV > peakLevel) peakLevel = absV;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, copy.length));
    const level = Math.min(100, Math.round(rms * 380));
    options?.onLevel?.(level);
  };

  source.connect(processor);
  processor.connect(silentGain);
  silentGain.connect(audioCtx.destination);

  const cleanup = () => {
    if (closed) return;
    closed = true;
    try {
      processor.disconnect();
      source.disconnect();
      silentGain.disconnect();
    } catch {
      // ignore disconnect errors
    }
    try {
      stream.getTracks().forEach((t) => t.stop());
    } catch {
      // ignore
    }
    try {
      if (audioCtx.state !== 'closed') {
        audioCtx.close().catch(() => {});
      }
    } catch {
      // ignore
    }
    options?.onLevel?.(0);
  };

  return {
    cancel: () => {
      cleanup();
    },
    stop: async () => {
      const nativeRate = audioCtx.sampleRate || 48000;
      const durationSec = Math.max(0.1, (Date.now() - startedAt) / 1000);
      cleanup();

      const merged = new Float32Array(totalFrames);
      let pos = 0;
      for (const ch of chunks) {
        merged.set(ch, pos);
        pos += ch.length;
      }
      const pcm16k = downsampleTo16k(merged, nativeRate, 16000);
      const blob = encodePcm16Wav(pcm16k, 16000);
      return { blob, durationSec, peakLevel };
    },
  };
}
