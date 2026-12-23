package com.voxtrace.app.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

data class DecodedAudioClip(
    val pcm16k: FloatArray,
    val durationSec: Float,
    val sampleRate: Int,
    val rms: Float,
    val qualityOk: Boolean,
    val qualityMessage: String
)

// Shared in-memory audio decoder for Single, Dual, and Family Vault screens.
// Decodes .wav, .mp3, .flac, .ogg / .opus URIs and mic buffers into normalized
// 16 kHz mono PCM FloatArray with a 0.5s minimum guard and 30s maximum cap.
object AudioDecoder {

    const val TARGET_SAMPLE_RATE = 16_000
    const val MIN_DURATION_SEC = 0.5f
    const val MAX_DURATION_SEC = 30
    private const val MAX_SAMPLES_16K = TARGET_SAMPLE_RATE * MAX_DURATION_SEC
    private const val CODEC_TIMEOUT_US = 10_000L

    fun decodeUri(context: Context, uri: Uri): DecodedAudioClip {
        val extractor = MediaExtractor()
        var codec: MediaCodec? = null

        try {
            extractor.setDataSource(context, uri, null)

            var audioTrackIndex = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val trackFormat = extractor.getTrackFormat(i)
                val mime = trackFormat.getString(MediaFormat.KEY_MIME) ?: continue
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    format = trackFormat
                    break
                }
            }

            if (audioTrackIndex == -1 || format == null) {
                throw IllegalArgumentException("No audio track found in selected file.")
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val inputSampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            val channelCount = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val bufferInfo = MediaCodec.BufferInfo()
            val maxInputSamples = inputSampleRate * MAX_DURATION_SEC
            val monoSamples = ArrayList<Float>(minOf(maxInputSamples, 480_000))

            var inputDone = false
            var outputDone = false

            while (!outputDone && monoSamples.size < maxInputSamples) {
                if (!inputDone) {
                    val inIndex = codec.dequeueInputBuffer(CODEC_TIMEOUT_US)
                    if (inIndex >= 0) {
                        val inBuffer = codec.getInputBuffer(inIndex)!!
                        val sampleSize = extractor.readSampleData(inBuffer, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(inIndex, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(inIndex, 0, sampleSize, extractor.sampleTime, 0)
                            extractor.advance()
                        }
                    }
                }

                val outIndex = codec.dequeueOutputBuffer(bufferInfo, CODEC_TIMEOUT_US)
                if (outIndex >= 0) {
                    val outBuffer = codec.getOutputBuffer(outIndex)
                    if (outBuffer != null && bufferInfo.size > 0) {
                        outBuffer.position(bufferInfo.offset)
                        outBuffer.limit(bufferInfo.offset + bufferInfo.size)
                        val shortBuffer = outBuffer.asShortBuffer()
                        val frameShorts = ShortArray(shortBuffer.remaining())
                        shortBuffer.get(frameShorts)

                        var idx = 0
                        while (idx + channelCount <= frameShorts.size && monoSamples.size < maxInputSamples) {
                            var sum = 0f
                            for (c in 0 until channelCount) {
                                sum += frameShorts[idx + c] / 32768.0f
                            }
                            monoSamples.add(sum / channelCount)
                            idx += channelCount
                        }
                    }
                    codec.releaseOutputBuffer(outIndex, false)
                    if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true
                    }
                }
            }

            val rawMono = FloatArray(monoSamples.size) { monoSamples[it] }
            val pcm16k = if (inputSampleRate == TARGET_SAMPLE_RATE) {
                rawMono
            } else {
                resampleLinear(rawMono, inputSampleRate, TARGET_SAMPLE_RATE)
            }
            return fromPcmBuffer(pcm16k)
        } finally {
            try { codec?.stop() } catch (_: Exception) {}
            try { codec?.release() } catch (_: Exception) {}
            try { extractor.release() } catch (_: Exception) {}
        }
    }

    fun fromPcmBuffer(rawPcm16k: FloatArray): DecodedAudioClip {
        val capped = if (rawPcm16k.size > MAX_SAMPLES_16K) {
            rawPcm16k.copyOf(MAX_SAMPLES_16K)
        } else {
            rawPcm16k.copyOf()
        }
        val durationSec = capped.size.toFloat() / TARGET_SAMPLE_RATE
        if (durationSec < MIN_DURATION_SEC) {
            throw IllegalArgumentException("Audio clip is too short (${"%.2f".format(durationSec)}s). Minimum is 0.5s.")
        }

        val (rms, clippedRatio) = computeStats(capped)
        val (qualityOk, message) = when {
            rms < 0.004f -> Pair(false, "Very quiet audio — speak closer to the mic.")
            clippedRatio > 0.05f -> Pair(false, "Heavy clipping detected — audio may be distorted.")
            else -> Pair(true, "Quality OK (${"%.1f".format(durationSec)}s • 16 kHz mono)")
        }

        // Peak-normalize in memory
        var peak = 0f
        for (s in capped) {
            val a = abs(s)
            if (a > peak) peak = a
        }
        if (peak > 1e-6f) {
            for (i in capped.indices) {
                capped[i] = capped[i] / peak
            }
        }

        return DecodedAudioClip(
            pcm16k = capped,
            durationSec = durationSec,
            sampleRate = TARGET_SAMPLE_RATE,
            rms = rms,
            qualityOk = qualityOk,
            qualityMessage = message
        )
    }

    private fun computeStats(pcm: FloatArray): Pair<Float, Float> {
        var sumSq = 0.0
        var clipped = 0
        for (s in pcm) {
            sumSq += s * s
            if (abs(s) >= 0.985f) clipped++
        }
        val rms = sqrt(sumSq / max(1, pcm.size)).toFloat()
        val clipRatio = clipped.toFloat() / max(1, pcm.size)
        return Pair(rms, clipRatio)
    }

    private fun resampleLinear(input: FloatArray, srcRate: Int, dstRate: Int): FloatArray {
        val outLen = max(1, (input.size.toLong() * dstRate / srcRate).toInt())
        val output = FloatArray(outLen)
        val ratio = srcRate.toDouble() / dstRate
        for (i in 0 until outLen) {
            val srcPos = i * ratio
            val idx0 = srcPos.toInt().coerceIn(0, input.size - 1)
            val idx1 = (idx0 + 1).coerceIn(0, input.size - 1)
            val frac = (srcPos - idx0).toFloat()
            output[i] = input[idx0] * (1f - frac) + input[idx1] * frac
        }
        return output
    }
}