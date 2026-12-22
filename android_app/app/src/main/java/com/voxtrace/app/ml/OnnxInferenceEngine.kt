package com.voxtrace.app.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.util.Log
import java.nio.FloatBuffer

data class InferenceResult(
    val language: String,
    val syntheticProbability: Float,
    val inferenceTimeMs: Double,
    val triageZone: String
)

/**
 * Loads both English and Malayalam ONNX models once from assets/
 * and reuses OrtSession instances for fast (< 45 ms) on-device inference.
 */
class OnnxInferenceEngine(context: Context) {

    companion object {
        private const val TAG = "VoxTrace-ONNX"
        const val MODEL_ENGLISH = "voxtrace_english.onnx"
        const val MODEL_MALAYALAM = "voxtrace_malayalam.onnx"
        private const val FEATURE_COUNT = 314
    }

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val sessionOptions: OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(1)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }

    private var englishSession: OrtSession? = null
    private var malayalamSession: OrtSession? = null

    init {
        englishSession = loadModelFromAssets(context, MODEL_ENGLISH)
        malayalamSession = loadModelFromAssets(context, MODEL_MALAYALAM)
    }

    private fun loadModelFromAssets(context: Context, assetName: String): OrtSession? {
        return try {
            val bytes = context.assets.open(assetName).use { it.readBytes() }
            val session = env.createSession(bytes, sessionOptions)
            Log.i(TAG, "Loaded $assetName (${bytes.size / 1024} KB) | Input: ${session.inputNames}")
            session
        } catch (e: Exception) {
            Log.e(TAG, "Failed to load $assetName from assets/: ${e.message}")
            null
        }
    }

    /**
     * Runs single-sample inference using the selected language expert.
     * Matches Day 15 export contract: input="float_input" [1, 314], output[1]=probabilities [1, 2].
     */
    fun predict(features: FloatArray, language: String = "english"): InferenceResult {
        val useMalayalam = language.equals("malayalam", ignoreCase = true)
        val session = (if (useMalayalam) malayalamSession else englishSession)
            ?: englishSession
            ?: malayalamSession
            ?: throw IllegalStateException("No ONNX models loaded from assets/.")

        val inputName = session.inputNames.firstOrNull() ?: "float_input"
        val probOutputName = session.outputNames.elementAtOrNull(1) ?: session.outputNames.first()

        val shape = longArrayOf(1L, FEATURE_COUNT.toLong())
        val startNs = System.nanoTime()

        val syntheticProb = OnnxTensor.createTensor(env, FloatBuffer.wrap(features), shape).use { tensor ->
            session.run(mapOf(inputName to tensor), setOf(probOutputName)).use { results ->
                val rawValue = results[0].value
                when (rawValue) {
                    is Array<*> -> {
                        val row = rawValue[0] as? FloatArray
                        row?.getOrNull(1) ?: 0f
                    }
                    is FloatArray -> rawValue.getOrNull(1) ?: 0f
                    else -> 0f
                }
            }
        }

        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0
        val zone = when {
            syntheticProb <= 0.35f -> "REAL"
            syntheticProb >= 0.55f -> "SYNTHETIC"
            else -> "UNCERTAIN"
        }

        return InferenceResult(
            language = if (useMalayalam) "Malayalam" else "English",
            syntheticProbability = syntheticProb.coerceIn(0f, 1f),
            inferenceTimeMs = elapsedMs,
            triageZone = zone
        )
    }

    fun close() {
        try { englishSession?.close() } catch (_: Exception) {}
        try { malayalamSession?.close() } catch (_: Exception) {}
        try { sessionOptions.close() } catch (_: Exception) {}
        englishSession = null
        malayalamSession = null
        Log.i(TAG, "ONNX sessions closed cleanly.")
    }
}