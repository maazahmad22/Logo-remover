import { processCanvasFrame, clearTemporalCache, type ProcessingConfig, type RenderQuality } from './watermark-engine';
import { TemporalFiller, DEFAULT_LOOKAHEAD } from './temporal-fill';

export interface OfflineExportOptions {
  config: ProcessingConfig;
  quality: RenderQuality;
  /** Called with 0..1 as frames are processed. */
  onProgress?: (fraction: number, framesDone: number, info?: ExportProgressInfo) => void;
  signal?: AbortSignal;
  /** Override the per-quality look-ahead (frames on each side used for motion-compensated fill). */
  lookahead?: number;
}

export interface ExportProgressInfo {
  /** Fraction (0..1) of the masked pixels in the last frame recovered from other frames. */
  temporalFraction: number;
  /** Milliseconds spent on the last frame (flow + fill). */
  frameMs: number;
  /** Effective look-ahead in frames. */
  lookahead: number;
}

export interface OfflineExportResult {
  blob: Blob;
  /** File extension without the dot, e.g. "mp4". */
  extension: string;
  mimeType: string;
  frames: number;
  videoCodec: string;
  audioCodec: string | null;
  /** Mean fraction of masked pixels recovered from neighbouring frames (content-aware mode). */
  temporalFraction: number;
  /** Effective look-ahead used. */
  lookahead: number;
}

/** WebCodecs is required for frame-accurate decode and encode. */
export function isOfflineExportSupported(): boolean {
  return (
    typeof window !== 'undefined' &&
    typeof (window as unknown as { VideoDecoder?: unknown }).VideoDecoder !== 'undefined' &&
    typeof (window as unknown as { VideoEncoder?: unknown }).VideoEncoder !== 'undefined'
  );
}

/** Look-ahead the export will use for a quality tier (before memory limits). */
export function exportLookahead(quality: RenderQuality): number {
  return DEFAULT_LOOKAHEAD[quality];
}

/**
 * Decodes every frame of the source clip, runs the removal engine on it at the chosen
 * quality, and re-encodes it offline. Unlike MediaRecorder this is not tied to wall-clock
 * playback: no frames are dropped no matter how slow the fill is, and the output keeps the
 * source frame timestamps. Audio is re-encoded and carried across when present.
 *
 * Two decoders run over the track: an analysis decoder that stays `lookahead` frames
 * ahead and only keeps the small fill window of each frame, and a render decoder that
 * composites the finished fill onto the full frame for encoding. Whole frames are never
 * buffered, so memory stays flat for 4K and for long clips.
 */
export async function exportVideoOffline(
  source: Blob,
  options: OfflineExportOptions
): Promise<OfflineExportResult> {
  const mb = await import('mediabunny');
  const { config, quality, onProgress, signal } = options;

  const input = new mb.Input({ source: new mb.BlobSource(source), formats: mb.ALL_FORMATS });
  try {
    const videoTrack = await input.getPrimaryVideoTrack();
    if (!videoTrack) throw new Error('No video track found in this file.');
    if (!(await videoTrack.canDecode())) {
      throw new Error('Your browser cannot decode this video codec with WebCodecs.');
    }

    const width = await videoTrack.getDisplayWidth();
    const height = await videoTrack.getDisplayHeight();
    const duration = await input.computeDuration();
    const frameRate = (await videoTrack.computeFrameRateMetrics()).bestGuessFrameRate;

    // Prefer MP4/H.264 since it plays everywhere; fall back to WebM/VP9.
    const formats = [new mb.Mp4OutputFormat(), new mb.WebMOutputFormat()];
    let format: InstanceType<typeof mb.Mp4OutputFormat> | InstanceType<typeof mb.WebMOutputFormat> | null = null;
    let videoCodec: (typeof mb.VIDEO_CODECS)[number] | null = null;
    for (const candidate of formats) {
      const supported = candidate
        .getSupportedCodecs()
        .filter((c): c is (typeof mb.VIDEO_CODECS)[number] =>
          (mb.VIDEO_CODECS as readonly string[]).includes(c)
        );
      const ordered = (['avc', 'hevc', 'vp9', 'av1', 'vp8'] as const).filter((c) => supported.includes(c));
      const codec = await mb.getFirstEncodableVideoCodec(ordered, { width, height, frameRate });
      if (codec) {
        format = candidate;
        videoCodec = codec;
        break;
      }
    }
    if (!format || !videoCodec) {
      throw new Error('No supported video encoder is available in this browser.');
    }

    const output = new mb.Output({ format, target: new mb.BufferTarget() });

    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) throw new Error('Could not create a 2D canvas context.');

    const videoSource = new mb.CanvasSource(canvas, {
      codec: videoCodec,
      bitrate: quality === 'high' ? mb.QUALITY_VERY_HIGH : mb.QUALITY_HIGH,
      keyFrameInterval: 2,
    });
    output.addVideoTrack(videoSource);

    // Audio: re-encode into whatever the container accepts.
    const audioTrack = await input.getPrimaryAudioTrack();
    let audioSource: InstanceType<typeof mb.AudioSampleSource> | null = null;
    let audioCodec: string | null = null;
    if (audioTrack && (await audioTrack.canDecode())) {
      const supportedAudio = format
        .getSupportedCodecs()
        .filter((c): c is (typeof mb.AUDIO_CODECS)[number] =>
          (mb.AUDIO_CODECS as readonly string[]).includes(c)
        );
      const ordered = (['aac', 'opus'] as const).filter((c) => supportedAudio.includes(c));
      const codec = await mb.getFirstEncodableAudioCodec(ordered, {
        numberOfChannels: await audioTrack.getNumberOfChannels(),
        sampleRate: await audioTrack.getSampleRate(),
      });
      if (codec) {
        audioSource = new mb.AudioSampleSource({ codec, bitrate: mb.QUALITY_HIGH });
        output.addAudioTrack(audioSource);
        audioCodec = codec;
      }
    }

    await output.start();

    const throwIfAborted = () => {
      if (signal?.aborted) throw new DOMException('Export cancelled', 'AbortError');
    };

    const temporalKey = 'export';
    clearTemporalCache(temporalKey);
    const filler = new TemporalFiller({
      width,
      height,
      config,
      quality,
      lookahead: options.lookahead,
      temporalKey,
    });
    const win = filler.window;
    const K = filler.lookahead;

    // Analysis decoder: runs ahead and keeps only the fill window of each frame.
    const cropCanvas = document.createElement('canvas');
    cropCanvas.width = win.sw;
    cropCanvas.height = win.sh;
    const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: true });
    if (!cropCtx) throw new Error('Could not create a 2D canvas context.');

    const analysisSink = new mb.VideoSampleSink(videoTrack);
    const analysisIter = analysisSink.samples()[Symbol.asyncIterator]();
    let analysisIndex = 0;
    let analysisDone = false;
    const pumpAnalysis = async (upTo: number) => {
      while (!analysisDone && analysisIndex <= upTo) {
        const { value, done } = await analysisIter.next();
        if (done || !value) {
          analysisDone = true;
          filler.finish(analysisIndex - 1);
          break;
        }
        try {
          value.draw(cropCtx, win.sx, win.sy, win.sw, win.sh, 0, 0, win.sw, win.sh);
        } finally {
          value.close();
        }
        filler.pushFrame(analysisIndex, cropCtx.getImageData(0, 0, win.sw, win.sh).data);
        analysisIndex++;
      }
    };

    const renderSink = new mb.VideoSampleSink(videoTrack);
    let frames = 0;
    let temporalSum = 0;
    let lastYield = performance.now();
    try {
      for await (const sample of renderSink.samples()) {
        let frameMs = 0;
        let temporalFraction = 0;
        try {
          throwIfAborted();
          if (config.mode === 'content-aware') await pumpAnalysis(frames + K);
          throwIfAborted();
          sample.draw(ctx, 0, 0, width, height);
          const t0 = performance.now();
          if (config.mode === 'content-aware') {
            const stats = filler.process(frames, ctx);
            temporalFraction = stats.holePixels > 0 ? stats.temporalPixels / stats.holePixels : 0;
          } else {
            // A static alpha mask needs only the render decoder.
            processCanvasFrame(ctx, width, height, config, { quality });
          }
          frameMs = performance.now() - t0;
          temporalSum += temporalFraction;
          await videoSource.add(sample.timestamp, sample.duration);
        } finally {
          sample.close();
        }
        frames++;
        onProgress?.(duration > 0 ? Math.min(0.98, sample.timestamp / duration) : 0, frames, {
          temporalFraction,
          frameMs,
          lookahead: K,
        });

        // Keep the page responsive: hand control back to the event loop regularly.
        if (performance.now() - lastYield > 60) {
          await new Promise<void>((r) => setTimeout(r, 0));
          lastYield = performance.now();
        }
      }

      if (audioSource && audioTrack) {
        const audioSink = new mb.AudioSampleSink(audioTrack);
        for await (const sample of audioSink.samples()) {
          try {
            throwIfAborted();
            await audioSource.add(sample);
          } finally {
            sample.close();
          }
        }
      }

      await output.finalize();
    } catch (err) {
      if (output.state === 'started') {
        await output.cancel();
      }
      throw err;
    } finally {
      // Drain the analysis decoder so its resources are released.
      try {
        await analysisIter.return?.(undefined);
      } catch {
        // already finished
      }
      filler.dispose();
      clearTemporalCache(temporalKey);
    }

    const buffer = output.target.buffer;
    if (!buffer) throw new Error('Encoder produced no output.');
    onProgress?.(1, frames);

    return {
      blob: new Blob([buffer], { type: format.mimeType }),
      extension: format.fileExtension.replace(/^\./, ''),
      mimeType: format.mimeType,
      frames,
      videoCodec,
      audioCodec,
      temporalFraction: frames > 0 ? temporalSum / frames : 0,
      lookahead: K,
    };
  } finally {
    input.dispose();
  }
}
