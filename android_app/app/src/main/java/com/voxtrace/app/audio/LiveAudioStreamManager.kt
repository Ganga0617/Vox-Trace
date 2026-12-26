package com.voxtrace.app.audio

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import com.voxtrace.app.ml.OnnxInferenceEngine
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Shared live scoring payload used by ForensicMonitorService,
 * MainActivity, and LiveTrackerActivity.
 */
data class LiveScoreUpdate(
    val windowIndex: Long,
    val language: String,
    val rawProbability: Float,
    val smoothedProbability: Float,
    val inferenceTimeMs: Double,
    val triageZone: String,
    val isSilent: Boolean,
    val activeSpeaker: String = "Speaker A",
    val speakerASmoothed: Float = 0f,
    val speakerAZone: String = "STANDBY",
    val speakerBSmoothed: Float? = null,
    val speakerBZone: String? = null,
    val hasSpeakerB: Boolean = false
)

/**
 * Captures 16 kHz mono PCM audio in a 2.5s sliding window (500ms hop),
 * runs silence gating (RMS), extracts 314 biometric features, tracks
 * Speaker A / Speaker B, and runs local ONNX inference.
 */
class LiveAudioStreamManager(private val context: Context) {

    companion object {
        private const val TAG = "VoxTrace-Live"
        const val SAMPLE_RATE = 16_000
        private const val WINDOW_SIZE = 40_000   // 2.5 seconds
        private const val HOP_SIZE = 8_000       // 0.5 seconds
        private const val CHUNK_SIZE = 1_600     // 100 ms read chunks

        // Allows soft speakerphone audio while still blocking true 0.0000 OS-muted streams
        private const val SILENCE_RMS_THRESHOLD = 0.002f
    }

    @Volatile
    var activeLanguage: String = "english"

    @Volatile
    var onScoreUpdate: ((LiveScoreUpdate) -> Unit)? = null

    private val isStreaming = AtomicBoolean(false)
    private var executor: ExecutorService? = null
    private var audioRecord: AudioRecord? = null

    @SuppressLint("MissingPermission")
    fun start() {
        if (!isStreaming.compareAndSet(false, true)) {
            Log.w(TAG, "Stream already active — ignoring duplicate start().")
            return
        }

        executor = Executors.newSingleThreadExecutor()
        executor?.execute {
            val ringBuffer = AudioRingBuffer(windowSize = WINDOW_SIZE, hopSize = HOP_SIZE)
            val extractor = FeatureExtractor(SAMPLE_RATE)
            val speakerTracker = SpeakerDiarizer.LiveSpeakerTracker(3)
            var engine: OnnxInferenceEngine? = null
            var windowIndex = 0L

            try {
                engine = OnnxInferenceEngine(context)

                val minBufferBytes = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                )
                val bufferBytes = maxOf(minBufferBytes, SAMPLE_RATE * 2)

                audioRecord = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    bufferBytes
                )

                val recorder = audioRecord
                if (recorder == null || recorder.state != AudioRecord.STATE_INITIALIZED) {
                    Log.e(TAG, "AudioRecord failed to initialize.")
                    return@execute
                }

                recorder.startRecording()
                Log.i(TAG, "Started live 16kHz VOICE_RECOGNITION stream (2.5s window / 500ms hop).")

                val readBuffer = ShortArray(CHUNK_SIZE)

                while (isStreaming.get()) {
                    val readCount = recorder.read(readBuffer, 0, readBuffer.size)
                    if (readCount <= 0) continue

                    ringBuffer.write(readBuffer, readCount) { window ->
                        windowIndex++
                        val rms = ringBuffer.computeRms(window)
                        val lang = activeLanguage

                        if (rms < SILENCE_RMS_THRESHOLD) {
                            Log.d(
                                TAG,
                                "Window #$windowIndex | SILENT (RMS=${"%.4f".format(rms)}) | Skipping ONNX"
                            )
                            val prev = speakerTracker.currentState()
                            val prevActiveProb = if (prev.activeSpeaker == "Speaker B") {
                                prev.speakerBSmoothed ?: 0f
                            } else {
                                prev.speakerASmoothed
                            }

                            onScoreUpdate?.invoke(
                                LiveScoreUpdate(
                                    windowIndex = windowIndex,
                                    language = lang,
                                    rawProbability = 0f,
                                    smoothedProbability = prevActiveProb,
                                    inferenceTimeMs = 0.0,
                                    triageZone = "SILENT",
                                    isSilent = true,
                                    activeSpeaker = prev.activeSpeaker,
                                    speakerASmoothed = prev.speakerASmoothed,
                                    speakerAZone = prev.speakerAZone,
                                    speakerBSmoothed = prev.speakerBSmoothed,
                                    speakerBZone = prev.speakerBZone,
                                    hasSpeakerB = prev.hasSpeakerB
                                )
                            )
                        } else {
                            val features = extractor.extract(window)
                            val result = engine.predict(features, lang)
                            val state = speakerTracker.update(features, result.syntheticProbability)

                            val activeProb = if (state.activeSpeaker == "Speaker B") {
                                state.speakerBSmoothed ?: result.syntheticProbability
                            } else {
                                state.speakerASmoothed
                            }
                            val activeZone = if (state.activeSpeaker == "Speaker B") {
                                state.speakerBZone ?: SpeakerDiarizer.zoneOf(activeProb)
                            } else {
                                state.speakerAZone
                            }

                            Log.i(
                                TAG,
                                "Window #$windowIndex | [$lang] | RMS=${"%.4f".format(rms)} | " +
                                        "${state.activeSpeaker} | Raw: ${"%.3f".format(result.syntheticProbability)} | " +
                                        "Avg3: ${"%.3f".format(activeProb)} ($activeZone) | " +
                                        "Inference: ${"%.2f".format(result.inferenceTimeMs)} ms"
                            )

                            onScoreUpdate?.invoke(
                                LiveScoreUpdate(
                                    windowIndex = windowIndex,
                                    language = lang,
                                    rawProbability = result.syntheticProbability,
                                    smoothedProbability = activeProb,
                                    inferenceTimeMs = result.inferenceTimeMs,
                                    triageZone = activeZone,
                                    isSilent = false,
                                    activeSpeaker = state.activeSpeaker,
                                    speakerASmoothed = state.speakerASmoothed,
                                    speakerAZone = state.speakerAZone,
                                    speakerBSmoothed = state.speakerBSmoothed,
                                    speakerBZone = state.speakerBZone,
                                    hasSpeakerB = state.hasSpeakerB
                                )
                            )
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Live audio stream error: ${e.message}", e)
            } finally {
                isStreaming.set(false)
                releaseAudioRecord()
                try {
                    engine?.close()
                } catch (_: Exception) {
                }
                ringBuffer.reset()
                Log.i(TAG, "LiveAudioStreamManager resources released cleanly.")
            }
        }
    }

    fun stop() {
        isStreaming.set(false)
        releaseAudioRecord()
        executor?.shutdownNow()
        executor = null
    }

    private fun releaseAudioRecord() {
        val recorder = audioRecord ?: return
        try {
            if (recorder.recordingState == AudioRecord.RECORDSTATE_RECORDING) {
                recorder.stop()
            }
        } catch (_: Exception) {
        }
        try {
            recorder.release()
        } catch (_: Exception) {
        }
        audioRecord = null
    }
}