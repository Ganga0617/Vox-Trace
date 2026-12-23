package com.voxtrace.app.audio

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

/**
 * Lightweight Pure-Kotlin Dual-Speaker Diarization & Live Speaker Tracker.
 * Matches the Day 17 Python diarizer approach (energy VAD + 2-cluster K-Means)
 * with zero extra dependencies and zero extra FFT cost in live mode.
 */
object SpeakerDiarizer {

    data class Segment(
        val speaker: String,
        val startSample: Int,
        val endSample: Int,
        val startSec: Float,
        val endSec: Float
    )

    data class DiarizationResult(
        val numSpeakers: Int,
        val segments: List<Segment>,
        val tracks: Map<String, FloatArray>
    )

    /**
     * Compact 12-D speaker fingerprint reused directly from FeatureExtractor's 314-D vector:
     * - First 10 MFCC means (even indices 0, 2, ..., 18)
     * - Scaled Pitch F0 mean (index 288)
     * - Scaled Spectral Centroid mean (index 302)
     */
    fun extractFingerprint(features314: FloatArray): FloatArray {
        val fp = FloatArray(12)
        for (i in 0 until 10) {
            fp[i] = features314.getOrElse(i * 2) { 0f }
        }
        fp[10] = features314.getOrElse(288) { 0f } / 250f
        fp[11] = features314.getOrElse(302) { 0f } / 3500f
        return fp
    }

    /**
     * Offline diarization for recorded / uploaded clips in SingleAnalyzeActivity.
     * Splits active speech into Speaker A (first voice heard) and Speaker B PCM tracks.
     */
    fun diarize(pcm16k: FloatArray, sampleRate: Int = 16_000): DiarizationResult {
        val intervals = energyVadSegments(pcm16k, sampleRate)
        if (intervals.size < 2) {
            return DiarizationResult(
                numSpeakers = 1,
                segments = listOf(
                    Segment("Speaker A", 0, pcm16k.size, 0f, pcm16k.size.toFloat() / sampleRate)
                ),
                tracks = linkedMapOf("Speaker A" to pcm16k)
            )
        }

        val extractor = FeatureExtractor(sampleRate)
        val embeddings = Array(intervals.size) { idx ->
            val (s, e) = intervals[idx]
            val seg = pcm16k.copyOfRange(s, e)
            extractFingerprint(extractor.extract(seg))
        }

        val labels = kmeans2(embeddings)
        val segments = ArrayList<Segment>(intervals.size)
        val chunksA = ArrayList<FloatArray>()
        val chunksB = ArrayList<FloatArray>()
        val pad = FloatArray((sampleRate * 0.12f).toInt())

        for (i in intervals.indices) {
            val (s, e) = intervals[i]
            val name = if (labels[i] == 0) "Speaker A" else "Speaker B"
            segments.add(
                Segment(
                    speaker = name,
                    startSample = s,
                    endSample = e,
                    startSec = s.toFloat() / sampleRate,
                    endSec = e.toFloat() / sampleRate
                )
            )
            val slice = pcm16k.copyOfRange(s, e)
            if (labels[i] == 0) {
                chunksA.add(slice)
                chunksA.add(pad)
            } else {
                chunksB.add(slice)
                chunksB.add(pad)
            }
        }

        val tracks = linkedMapOf<String, FloatArray>()
        if (chunksA.isNotEmpty()) tracks["Speaker A"] = concat(chunksA)
        if (chunksB.isNotEmpty()) tracks["Speaker B"] = concat(chunksB)

        return DiarizationResult(
            numSpeakers = tracks.size,
            segments = segments,
            tracks = tracks
        )
    }

    private fun energyVadSegments(
        pcm: FloatArray,
        sr: Int,
        frameMs: Int = 50,
        minSegSec: Float = 0.65f,
        maxGapSec: Float = 0.35f
    ): List<Pair<Int, Int>> {
        val frameSize = (sr * frameMs) / 1000
        val numFrames = pcm.size / frameSize
        if (numFrames < 4) return listOf(0 to pcm.size)

        val rmsList = FloatArray(numFrames) { f ->
            val start = f * frameSize
            var sumSq = 0.0
            for (i in start until start + frameSize) {
                val s = pcm[i]
                sumSq += s * s
            }
            sqrt(sumSq / frameSize).toFloat()
        }

        val peakRms = rmsList.maxOrNull() ?: 0f
        if (peakRms < 1e-4f) return listOf(0 to pcm.size)
        val threshold = max(peakRms * 0.10f, 0.004f)

        val rawIntervals = ArrayList<Pair<Int, Int>>()
        var inSpeech = false
        var startIdx = 0
        for (f in 0 until numFrames) {
            val active = rmsList[f] >= threshold
            if (active && !inSpeech) {
                inSpeech = true
                startIdx = f * frameSize
            } else if (!active && inSpeech) {
                inSpeech = false
                rawIntervals.add(startIdx to (f * frameSize))
            }
        }
        if (inSpeech) rawIntervals.add(startIdx to pcm.size)
        if (rawIntervals.isEmpty()) return listOf(0 to pcm.size)

        val maxGapSamples = (maxGapSec * sr).toInt()
        val merged = ArrayList<IntArray>()
        for ((s, e) in rawIntervals) {
            if (merged.isEmpty()) {
                merged.add(intArrayOf(s, e))
            } else if (s - merged.last()[1] <= maxGapSamples) {
                merged.last()[1] = e
            } else {
                merged.add(intArrayOf(s, e))
            }
        }

        val minSamples = (minSegSec * sr).toInt()
        val filtered = merged.filter { (it[1] - it[0]) >= minSamples }.map { it[0] to it[1] }
        return if (filtered.isNotEmpty()) filtered else listOf(0 to pcm.size)
    }

    private fun kmeans2(features: Array<FloatArray>, maxIter: Int = 20): IntArray {
        val n = features.size
        if (n < 2) return IntArray(n)
        val dim = features[0].size

        val mean = FloatArray(dim)
        val std = FloatArray(dim)
        for (d in 0 until dim) {
            var s = 0.0
            for (i in 0 until n) s += features[i][d]
            mean[d] = (s / n).toFloat()
            var v = 0.0
            for (i in 0 until n) {
                val diff = features[i][d] - mean[d]
                v += diff * diff
            }
            std[d] = sqrt(v / n).toFloat() + 1e-6f
        }

        val norm = Array(n) { i ->
            FloatArray(dim) { d -> (features[i][d] - mean[d]) / std[d] }
        }

        // Seed centroids with the two farthest segments
        var bestI = 0
        var bestJ = 1
        var bestDist = -1f
        for (i in 0 until n) {
            for (j in i + 1 until n) {
                val d = euclidean(norm[i], norm[j])
                if (d > bestDist) {
                    bestDist = d
                    bestI = i
                    bestJ = j
                }
            }
        }

        var c0 = norm[bestI].copyOf()
        var c1 = norm[bestJ].copyOf()
        val labels = IntArray(n)

        for (iter in 0 until maxIter) {
            var changed = false
            for (i in 0 until n) {
                val lbl = if (euclidean(norm[i], c1) < euclidean(norm[i], c0)) 1 else 0
                if (lbl != labels[i]) {
                    labels[i] = lbl
                    changed = true
                }
            }
            if (!changed && iter > 0) break

            val sum0 = FloatArray(dim)
            val sum1 = FloatArray(dim)
            var cnt0 = 0
            var cnt1 = 0
            for (i in 0 until n) {
                if (labels[i] == 0) {
                    cnt0++
                    for (d in 0 until dim) sum0[d] += norm[i][d]
                } else {
                    cnt1++
                    for (d in 0 until dim) sum1[d] += norm[i][d]
                }
            }
            if (cnt0 > 0) c0 = FloatArray(dim) { d -> sum0[d] / cnt0 }
            if (cnt1 > 0) c1 = FloatArray(dim) { d -> sum1[d] / cnt1 }
        }

        // First voice heard is always labeled Speaker A (0)
        if (labels[0] == 1) {
            for (i in 0 until n) labels[i] = 1 - labels[i]
        }
        return labels
    }

    private fun euclidean(a: FloatArray, b: FloatArray): Float {
        var sum = 0.0
        for (i in a.indices) {
            val d = a[i] - b[i]
            sum += d * d
        }
        return sqrt(sum).toFloat()
    }

    private fun concat(chunks: List<FloatArray>): FloatArray {
        val total = chunks.sumOf { it.size }
        val out = FloatArray(total)
        var pos = 0
        for (c in chunks) {
            System.arraycopy(c, 0, out, pos, c.size)
            pos += c.size
        }
        return out
    }

    fun zoneOf(score: Float): String = when {
        score <= 0.35f -> "REAL"
        score >= 0.55f -> "SYNTHETIC"
        else -> "UNCERTAIN"
    }

    /**
     * Real-time Speaker A / Speaker B tracker for LiveAudioStreamManager.
     * Reuses the 314-D feature vector already computed for ONNX (zero extra FFT).
     * Uses confidence-gated switching so brief noise/coughs do not spawn a fake Speaker B.
     */
    class LiveSpeakerTracker(
        private val smoothingWindow: Int = 3,
        private val switchCosineThreshold: Float = 0.90f,
        private val strongSwitchThreshold: Float = 0.78f
    ) {
        data class TrackedState(
            val activeSpeaker: String,
            val speakerASmoothed: Float,
            val speakerAZone: String,
            val speakerBSmoothed: Float?,
            val speakerBZone: String?,
            val hasSpeakerB: Boolean
        )

        private var centroidA: FloatArray? = null
        private var centroidB: FloatArray? = null
        private val scoresA = ArrayDeque<Float>(smoothingWindow)
        private val scoresB = ArrayDeque<Float>(smoothingWindow)
        private var candidateBStreak = 0
        private var lastActiveSpeaker = "Speaker A"

        fun reset() {
            centroidA = null
            centroidB = null
            scoresA.clear()
            scoresB.clear()
            candidateBStreak = 0
            lastActiveSpeaker = "Speaker A"
        }

        fun update(features314: FloatArray, syntheticProb: Float): TrackedState {
            val fp = extractFingerprint(features314)
            val cA = centroidA

            val assignedSpeaker: String = when {
                cA == null -> {
                    centroidA = fp.copyOf()
                    "Speaker A"
                }
                centroidB == null -> {
                    val simA = cosineSimilarity(fp, cA)
                    if (simA < strongSwitchThreshold) {
                        centroidB = fp.copyOf()
                        candidateBStreak = 0
                        "Speaker B"
                    } else if (simA < switchCosineThreshold) {
                        candidateBStreak++
                        if (candidateBStreak >= 2) {
                            centroidB = fp.copyOf()
                            candidateBStreak = 0
                            "Speaker B"
                        } else {
                            "Speaker A"
                        }
                    } else {
                        candidateBStreak = 0
                        updateCentroid(cA, fp, alpha = 0.15f)
                        "Speaker A"
                    }
                }
                else -> {
                    val cB = centroidB!!
                    val simA = cosineSimilarity(fp, cA)
                    val simB = cosineSimilarity(fp, cB)
                    if (simB > simA + 0.015f) {
                        updateCentroid(cB, fp, alpha = 0.15f)
                        "Speaker B"
                    } else {
                        updateCentroid(cA, fp, alpha = 0.15f)
                        "Speaker A"
                    }
                }
            }

            lastActiveSpeaker = assignedSpeaker
            if (assignedSpeaker == "Speaker A") {
                if (scoresA.size >= smoothingWindow) scoresA.removeFirst()
                scoresA.addLast(syntheticProb)
            } else {
                if (scoresB.size >= smoothingWindow) scoresB.removeFirst()
                scoresB.addLast(syntheticProb)
            }

            val avgA = if (scoresA.isNotEmpty()) scoresA.average().toFloat() else syntheticProb
            val avgB = if (scoresB.isNotEmpty()) scoresB.average().toFloat() else null

            return TrackedState(
                activeSpeaker = assignedSpeaker,
                speakerASmoothed = avgA,
                speakerAZone = zoneOf(avgA),
                speakerBSmoothed = avgB,
                speakerBZone = avgB?.let { zoneOf(it) },
                hasSpeakerB = avgB != null
            )
        }

        fun currentState(): TrackedState {
            val avgA = if (scoresA.isNotEmpty()) scoresA.average().toFloat() else 0f
            val avgB = if (scoresB.isNotEmpty()) scoresB.average().toFloat() else null
            return TrackedState(
                activeSpeaker = lastActiveSpeaker,
                speakerASmoothed = avgA,
                speakerAZone = if (scoresA.isNotEmpty()) zoneOf(avgA) else "STANDBY",
                speakerBSmoothed = avgB,
                speakerBZone = avgB?.let { zoneOf(it) },
                hasSpeakerB = avgB != null
            )
        }

        private fun updateCentroid(target: FloatArray, sample: FloatArray, alpha: Float) {
            for (i in target.indices) {
                target[i] = target[i] * (1f - alpha) + sample[i] * alpha
            }
        }

        private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
            var dot = 0.0
            var nA = 0.0
            var nB = 0.0
            for (i in a.indices) {
                dot += a[i] * b[i]
                nA += a[i] * a[i]
                nB += b[i] * b[i]
            }
            val denom = sqrt(max(1e-12, nA)) * sqrt(max(1e-12, nB))
            return abs(dot / denom).toFloat()
        }
    }
}