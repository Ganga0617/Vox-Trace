package com.voxtrace.app.audio

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

data class DecodedAudio(
    val pcm16k: FloatArray,
    val durationSec: Float,
    val sampleRate: Int,
    val launderingWarning: Boolean,
    val launderingReason: String
)

/**
 * Zero-bloat in-memory audio decoder using Android's built-in MediaExtractor + MediaCodec.
 * Converts shared .opus / .ogg / audio URIs into 16 kHz mono PCM FloatArray (capped at 30s).
 */
object AudioDecoderHelper {

    const val TARGET_SAMPLE_RATE = 16_000
    private const val MAX_DURATION_SEC = 30
    private const val MAX_SAMPLES_16K = TARGET_SAMPLE_RATE * MAX_DURATION_SEC
    private const val CODEC_TIMEOUT_US = 10_000L

    fun decodeUriTo16kMono(context: Context, uri: Uri): DecodedAudio {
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
                throw IllegalArgumentException("No audio track found in the shared file.")
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = format.getString(MediaFormat.KEY_MIME)!!
            val inputSampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            val channelCount = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT)

            codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val bufferInfo = MediaCodec.BufferInfo()
            val monoSamples = ArrayList<Float>(minOf(inputSampleRate * MAX_DURATION_SEC, 480_000))
            val maxInputSamples = inputSampleRate * MAX_DURATION_SEC

            var inputDone = false
            var outputDone = false

            while (!outputDone && monoSamples.size < maxInputSamples) {
                if (!inputDone) {
                    val inIndex = codec.dequeueInputBuffer(CODEC_TIMEOUT_US)
                    if (inIndex >= 0) {
                        val inBuffer = codec.getInputBuffer(inIndex)!!
                        val sampleSize = extractor.readSampleData(inBuffer, 0)
                        if (sampleSize < 0) {
                            codec.queueInputBuffer(
                                inIndex, 0, 0, 0L,
                                MediaCodec.BUFFER_FLAG_END_OF_STREAM
                            )
                            inputDone = true
                        } else {
                            codec.queueInputBuffer(
                                inIndex, 0, sampleSize,
                                extractor.sampleTime, 0
                            )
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

            if (monoSamples.size < inputSampleRate / 2) {
                throw IllegalArgumentException("Voice note is too short (under 0.5 seconds).")
            }

            val rawMono = FloatArray(monoSamples.size) { monoSamples[it] }
            val pcm16k = if (inputSampleRate == TARGET_SAMPLE_RATE) {
                rawMono
            } else {
                resampleLinear(rawMono, inputSampleRate, TARGET_SAMPLE_RATE)
            }

            val capped = if (pcm16k.size > MAX_SAMPLES_16K) {
                pcm16k.copyOf(MAX_SAMPLES_16K)
            } else {
                pcm16k
            }

            val durationSec = capped.size.toFloat() / TARGET_SAMPLE_RATE
            val (hasWarning, reason) = checkAudioLaundering(capped)

            return DecodedAudio(
                pcm16k = capped,
                durationSec = durationSec,
                sampleRate = TARGET_SAMPLE_RATE,
                launderingWarning = hasWarning,
                launderingReason = reason
            )
        } finally {
            try { codec?.stop() } catch (_: Exception) {}
            try { codec?.release() } catch (_: Exception) {}
            try { extractor.release() } catch (_: Exception) {}
        }
    }

    /** Fast linear resampler to 16 kHz mono PCM. */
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

    /**
     * Lightweight on-device check for disguised background noise or heavy clipping
     * ("audio laundering"). Flags unusually high noise floor or flat/clipped peaks.
     */
    private fun checkAudioLaundering(pcm: FloatArray): Pair<Boolean, String> {
        var sumSq = 0.0
        var clippedCount = 0
        for (s in pcm) {
            sumSq += s * s
            if (abs(s) >= 0.985f) clippedCount++
        }
        val rms = sqrt(sumSq / pcm.size).toFloat()
        val clipRatio = clippedCount.toFloat() / pcm.size

        // Estimate quiet-frame energy (bottom 15% of 20 ms chunks)
        val chunkSize = 320
        val numChunks = pcm.size / chunkSize
        if (numChunks >= 10) {
            val chunkRms = FloatArray(numChunks) { c ->
                var cSq = 0.0
                val start = c * chunkSize
                for (i in start until start + chunkSize) cSq += pcm[i] * pcm[i]
                sqrt(cSq / chunkSize).toFloat()
            }
            chunkRms.sort()
            val noiseFloor = chunkRms[(numChunks * 0.15).toInt()]
            if (noiseFloor > 0.08f) {
                return Pair(
                    true,
                    "Heavy background noise detected (possible noise-masking / audio laundering)."
                )
            }
        }

        if (clipRatio > 0.03f) {
            return Pair(
                true,
                "Severe audio clipping/distortion detected (possible re-recording)."
            )
        }
        if (rms < 0.005f) {
            return Pair(
                true,
                "Very low volume detected — accuracy may be reduced."
            )
        }

        return Pair(false, "")
    }
}