package com.voxtrace.app.audio

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.util.Log
import com.voxtrace.app.ml.InferenceResult
import com.voxtrace.app.ml.OnnxInferenceEngine
import java.util.concurrent.atomic.AtomicBoolean

data class LiveScoreUpdate(
    val windowIndex: Long,
    val language: String,
    val rawProbability: Float,
    val smoothedProbability: Float,
    val inferenceTimeMs: Double,
    val triageZone: String,
    val isSilent: Boolean,
    val activeSpeaker: String = "Speaker A",
    val speakerASmoothed: Float = smoothedProbability,
    val speakerAZone: String = triageZone,
    val speakerBSmoothed: Float? = null,
    val speakerBZone: String? = null,
    val hasSpeakerB: Boolean = false
)

/**
 * Day 21 + Dual-Speaker Live Tracking Pipeline:
 * 16 kHz 16-bit mono PCM AudioRecord -> 2.5s Ring Buffer (500 ms hop)
 * -> Silence Gate (VAD) -> 314-Feature Extractor -> ONNX Engine
 * -> LiveSpeakerTracker (Separate Avg3 rolling scores for Speaker A & Speaker B).
 */
class LiveAudioStreamManager(private val context: Context) {

    companion object {
        private const val TAG = "VoxTrace-Live"
        private const val SAMPLE_RATE = 16_000
        private const val CHANNEL_CONFIG = AudioFormat.CHANNEL_IN_MONO
        private const val AUDIO_FORMAT = AudioFormat.ENCODING_PCM_16BIT
        private const val SILENCE_RMS_THRESHOLD = 0.0005f
        private const val SMOOTHING_WINDOW = 3
    }

    @Volatile
    var activeLanguage: String = "english"

    @Volatile
    var onScoreUpdate: ((LiveScoreUpdate) -> Unit)? = null

    private val running = AtomicBoolean(false)
    private var captureThread: Thread? = null
    private var audioRecord: AudioRecord? = null
    private var onnxEngine: OnnxInferenceEngine? = null

    private val ringBuffer = AudioRingBuffer(windowSize = 40_000, hopSize = 8_000)
    private val extractor = FeatureExtractor(SAMPLE_RATE)
    private val speakerTracker = SpeakerDiarizer.LiveSpeakerTracker(SMOOTHING_WINDOW)
    private var windowCounter = 0L

    @SuppressLint("MissingPermission")
    fun start() {
        if (!running.compareAndSet(false, true)) return

        windowCounter = 0L
        speakerTracker.reset()
        ringBuffer.reset()

        captureThread = Thread({
            try {
                onnxEngine = OnnxInferenceEngine(context)

                val minBufferBytes = AudioRecord.getMinBufferSize(
                    SAMPLE_RATE,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT
                )
                val bufferBytes = maxOf(minBufferBytes, 8_000 * 2)

                audioRecord = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    SAMPLE_RATE,
                    CHANNEL_CONFIG,
                    AUDIO_FORMAT,
                    bufferBytes
                )

                if (audioRecord?.state != AudioRecord.STATE_INITIALIZED) {
                    Log.e(TAG, "AudioRecord failed to initialize.")
                    return@Thread
                }

                val readChunk = ShortArray(1600)
                audioRecord?.startRecording()
                Log.i(TAG, "Live AudioRecord started (VOICE_RECOGNITION | 16 kHz, 16-bit mono PCM | Dual-Speaker Tracking ON).")

                while (running.get() && !Thread.currentThread().isInterrupted) {
                    val readCount = audioRecord?.read(readChunk, 0, readChunk.size) ?: -1
                    if (readCount > 0) {
                        ringBuffer.write(readChunk, readCount) { window ->
                            processWindow(window)
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "Stream error: ${e.message}")
            } finally {
                cleanupResources()
            }
        }, "VoxTrace-AudioLoop").also { it.start() }
    }

    private fun processWindow(window: FloatArray) {
        windowCounter++
        val rms = ringBuffer.computeRms(window)

        if (rms < SILENCE_RMS_THRESHOLD) {
            val prev = speakerTracker.currentState()
            Log.d(TAG, "Window #$windowCounter | SILENT (RMS=${"%.4f".format(rms)}) | Skipping ONNX")
            onScoreUpdate?.invoke(
                LiveScoreUpdate(
                    windowIndex = windowCounter,
                    language = activeLanguage,
                    rawProbability = 0f,
                    smoothedProbability = if (prev.activeSpeaker == "Speaker B") prev.speakerBSmoothed ?: 0f else prev.speakerASmoothed,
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
            return
        }

        val engine = onnxEngine ?: return
        val features = extractor.extract(window)
        val result: InferenceResult = engine.predict(features, activeLanguage)
        val state = speakerTracker.update(features, result.syntheticProbability)

        val activeSmoothed = if (state.activeSpeaker == "Speaker B") {
            state.speakerBSmoothed ?: result.syntheticProbability
        } else {
            state.speakerASmoothed
        }
        val activeZone = if (state.activeSpeaker == "Speaker B") {
            state.speakerBZone ?: SpeakerDiarizer.zoneOf(activeSmoothed)
        } else {
            state.speakerAZone
        }

        Log.i(
            TAG,
            "Window #$windowCounter | [${state.activeSpeaker}] | " +
                    "Raw: ${"%.3f".format(result.syntheticProbability)} | " +
                    "A: ${"%.2f".format(state.speakerASmoothed)} (${state.speakerAZone}) | " +
                    "B: ${state.speakerBSmoothed?.let { "%.2f".format(it) } ?: "--"} | " +
                    "Inference: ${"%.2f".format(result.inferenceTimeMs)} ms"
        )

        onScoreUpdate?.invoke(
            LiveScoreUpdate(
                windowIndex = windowCounter,
                language = result.language,
                rawProbability = result.syntheticProbability,
                smoothedProbability = activeSmoothed,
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

    fun stop() {
        if (running.compareAndSet(true, false)) {
            captureThread?.interrupt()
            captureThread = null
            cleanupResources()
            Log.i(TAG, "Live audio stream stopped cleanly.")
        }
    }

    @Synchronized
    private fun cleanupResources() {
        try { audioRecord?.stop() } catch (_: Exception) {}
        try { audioRecord?.release() } catch (_: Exception) {}
        audioRecord = null

        onnxEngine?.close()
        onnxEngine = null
    }
}