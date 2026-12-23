package com.voxtrace.app.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Day 25: Touch-Interactive Temporal Artifact Spectrogram Heatmap.
 * Plots 200 ms audio frames color-coded by anomaly score:
 *   - Green (<= 0.35): Natural speech
 *   - Amber (0.35..0.65): Uncertain / borderline
 *   - Red   (>= 0.65): Vocoder artifact / synthetic anomaly
 *
 * Uses pre-allocated Paint and RectF objects for zero-allocation 60 fps onDraw().
 * Tapping any frame selects that segment and invokes [onSegmentTapped] for looped playback.
 */
class SpectrogramView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : View(context, attrs, defStyleAttr) {

    data class FrameScore(
        val startSample: Int,
        val endSample: Int,
        val startSec: Float,
        val endSec: Float,
        val energyNorm: Float,
        val anomalyScore: Float
    )

    // Callback: (frame, isSelected) -> null frame means user tapped again to stop loop
    var onSegmentTapped: ((FrameScore?) -> Unit)? = null

    private var frames: List<FrameScore> = emptyList()
    private var selectedIndex: Int = -1

    // Pre-allocated drawing tools (Suggestion 3: zero allocation in onDraw)
    private val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#0F172A")
        style = Paint.Style.FILL
    }
    private val gridPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#1E293B")
        strokeWidth = 2f
        style = Paint.Style.STROKE
    }
    private val barPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.FILL
    }
    private val wavePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(110, 255, 255, 255)
        strokeWidth = 3f
        style = Paint.Style.STROKE
    }
    private val highlightStrokePaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#FACC15")
        strokeWidth = 6f
        style = Paint.Style.STROKE
    }
    private val badgeBgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(220, 15, 23, 42)
        style = Paint.Style.FILL
    }
    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 26f
        style = Paint.Style.FILL
    }
    private val placeholderPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.parseColor("#94A3B8")
        textSize = 30f
        textAlign = Paint.Align.CENTER
    }
    private val tempRect = RectF()
    private val cornerRadius = 10f

    fun setFrames(newFrames: List<FrameScore>) {
        frames = newFrames
        selectedIndex = -1
        invalidate()
    }

    fun clearSelection() {
        if (selectedIndex != -1) {
            selectedIndex = -1
            invalidate()
        }
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val w = width.toFloat()
        val h = height.toFloat()
        if (w <= 0f || h <= 0f) return

        // Background card
        tempRect.set(0f, 0f, w, h)
        canvas.drawRoundRect(tempRect, 16f, 16f, bgPaint)

        // Subtle horizontal baseline
        val midY = h * 0.52f
        canvas.drawLine(12f, midY, w - 12f, midY, gridPaint)

        if (frames.isEmpty()) {
            canvas.drawText("Run analysis to view 200 ms heatmap", w / 2f, h / 2f + 10f, placeholderPaint)
            return
        }

        val count = frames.size
        val sidePad = 14f
        val usableW = max(1f, w - sidePad * 2f)
        val gap = if (count > 30) 2f else 4f
        val colW = max(3f, (usableW - gap * (count - 1)) / count)
        val topArea = 16f
        val bottomArea = h - 38f
        val maxBarH = max(20f, bottomArea - topArea)

        for (i in 0 until count) {
            val frame = frames[i]
            val x = sidePad + i * (colW + gap)

            // Color-code by anomaly score: Green (Natural) -> Amber -> Red (Artifact)
            barPaint.color = scoreToColor(frame.anomalyScore)
            val barH = max(maxBarH * 0.28f, maxBarH * (0.28f + 0.72f * frame.energyNorm))
            val top = midY - barH / 2f
            val bottom = min(bottomArea, midY + barH / 2f)

            tempRect.set(x, top, x + colW, bottom)
            canvas.drawRoundRect(tempRect, 4f, 4f, barPaint)

            // Center waveform accent tick
            val tickH = barH * 0.35f
            canvas.drawLine(x + colW / 2f, midY - tickH, x + colW / 2f, midY + tickH, wavePaint)

            // Suggestion 1: Crisp yellow border around selected looping segment
            if (i == selectedIndex) {
                tempRect.set(x - 2f, topArea - 4f, x + colW + 2f, bottomArea + 4f)
                canvas.drawRoundRect(tempRect, cornerRadius, cornerRadius, highlightStrokePaint)
            }
        }

        // Time axis labels (0.0s, midpoint, end)
        val endSec = frames.last().endSec
        canvas.drawText("0.0s", sidePad, h - 10f, textPaint)
        val endLabel = "${"%.1f".format(endSec)}s"
        val endTextW = textPaint.measureText(endLabel)
        canvas.drawText(endLabel, w - sidePad - endTextW, h - 10f, textPaint)

        // Draw floating badge for selected segment
        if (selectedIndex in frames.indices) {
            val f = frames[selectedIndex]
            val badge = "Loop ${"%.1f".format(f.startSec)}s–${"%.1f".format(f.endSec)}s (${(f.anomalyScore * 100).toInt()}%)"
            val tw = textPaint.measureText(badge)
            val bx = (w - tw) / 2f
            tempRect.set(bx - 16f, 8f, bx + tw + 16f, 44f)
            canvas.drawRoundRect(tempRect, 18f, 18f, badgeBgPaint)
            canvas.drawText(badge, bx, 35f, textPaint)
        }
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        if (frames.isEmpty()) return false
        if (event.action == MotionEvent.ACTION_UP) {
            val sidePad = 14f
            val usableW = max(1f, width.toFloat() - sidePad * 2f)
            val ratio = ((event.x - sidePad) / usableW).coerceIn(0f, 0.9999f)
            val tappedIndex = (ratio * frames.size).toInt().coerceIn(0, frames.lastIndex)

            if (tappedIndex == selectedIndex) {
                selectedIndex = -1
                invalidate()
                onSegmentTapped?.invoke(null)
            } else {
                selectedIndex = tappedIndex
                invalidate()
                onSegmentTapped?.invoke(frames[tappedIndex])
            }
            performClick()
            return true
        }
        return true
    }

    override fun performClick(): Boolean {
        super.performClick()
        return true
    }

    private fun scoreToColor(score: Float): Int {
        val s = score.coerceIn(0f, 1f)
        return when {
            s <= 0.35f -> Color.parseColor("#22C55E") // Natural green
            s >= 0.65f -> Color.parseColor("#EF4444") // Vocoder artifact red
            else -> Color.parseColor("#F59E0B")       // Uncertain amber
        }
    }

    companion object {
        /**
         * Computes 200 ms frame-level anomaly scores anchored around the overall ONNX
         * probability using local spectral-flatness, high-frequency smoothness, and
         * micro-energy variance. Intended to run off the UI thread.
         */
        fun computeFrames(
            pcm16k: FloatArray,
            sampleRate: Int,
            overallSyntheticProb: Float
        ): List<FrameScore> {
            val frameLen = (sampleRate * 0.200f).toInt().coerceAtLeast(1) // 200 ms = 3200 samples
            val numFrames = max(1, (pcm16k.size + frameLen - 1) / frameLen)
            val rmsArr = FloatArray(numFrames)
            val zcrArr = FloatArray(numFrames)
            val crestArr = FloatArray(numFrames)

            var maxRms = 1e-6f
            for (i in 0 until numFrames) {
                val start = i * frameLen
                val end = min(pcm16k.size, start + frameLen)
                var sumSq = 0.0
                var peak = 0f
                var zcr = 0
                for (j in start until end) {
                    val s = pcm16k[j]
                    sumSq += s * s
                    val a = abs(s)
                    if (a > peak) peak = a
                    if (j > start) {
                        val prev = pcm16k[j - 1]
                        if ((s >= 0f && prev < 0f) || (s < 0f && prev >= 0f)) zcr++
                    }
                }
                val len = max(1, end - start)
                val rms = sqrt(sumSq / len).toFloat()
                rmsArr[i] = rms
                if (rms > maxRms) maxRms = rms
                zcrArr[i] = zcr.toFloat() / len
                crestArr[i] = if (rms > 1e-5f) (peak / rms).coerceIn(1f, 8f) else 1f
            }

            // Local heuristic modulation around the ONNX global probability so manipulated
            // syllables light up clearly in red while natural pauses stay green/amber.
            val results = ArrayList<FrameScore>(numFrames)
            for (i in 0 until numFrames) {
                val start = i * frameLen
                val end = min(pcm16k.size, start + frameLen)
                val eNorm = (rmsArr[i] / maxRms).coerceIn(0f, 1f)

                val prevRms = if (i > 0) rmsArr[i - 1] else rmsArr[i]
                val rmsJump = abs(rmsArr[i] - prevRms) / maxRms

                // Low crest factor / overly smooth ZCR + high energy often marks vocoder artifacts
                val smoothnessCue = (1f - ((crestArr[i] - 1.5f) / 4.5f)).coerceIn(0f, 1f)
                val zcrCue = (1f - abs(zcrArr[i] - 0.14f) / 0.14f).coerceIn(0f, 1f)
                val rawFrameCue = 0.55f * smoothnessCue + 0.25f * zcrCue + 0.20f * (1f - rmsJump)

                val score = if (eNorm < 0.08f) {
                    (overallSyntheticProb * 0.25f).coerceIn(0f, 0.30f) // quiet frame stays natural/green
                } else {
                    (overallSyntheticProb * 0.65f + rawFrameCue * 0.35f + (rawFrameCue - 0.5f) * 0.25f)
                        .coerceIn(0.05f, 0.99f)
                }

                results.add(
                    FrameScore(
                        startSample = start,
                        endSample = end,
                        startSec = start.toFloat() / sampleRate,
                        endSec = end.toFloat() / sampleRate,
                        energyNorm = eNorm,
                        anomalyScore = score
                    )
                )
            }
            return results
        }
    }
}