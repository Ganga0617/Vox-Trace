package com.voxtrace.app.audio

import kotlin.math.sqrt

/**
 * Zero-allocation circular ring buffer for 16 kHz mono PCM audio.
 * Window size: 2.5 seconds (40,000 samples)
 * Hop/Stride : 0.5 seconds (8,000 samples)
 */
class AudioRingBuffer(
    private val windowSize: Int = 40_000,
    private val hopSize: Int = 8_000
) {
    private val buffer = FloatArray(windowSize)
    private var writePos = 0
    private var totalWritten = 0L
    private var samplesSinceLastHop = 0

    // Reusable output snapshot array (zero heap allocation per window)
    private val snapshot = FloatArray(windowSize)

    /**
     * Pushes normalized PCM samples [-1.0f, 1.0f] into the ring buffer.
     * Calls [onWindowReady] once per hop once the initial 2.5s window is filled.
     */
    @Synchronized
    fun write(samples: ShortArray, count: Int, onWindowReady: (FloatArray) -> Unit) {
        for (i in 0 until count) {
            buffer[writePos] = samples[i] / 32768.0f
            writePos = (writePos + 1) % windowSize
            totalWritten++
            samplesSinceLastHop++

            if (totalWritten >= windowSize && samplesSinceLastHop >= hopSize) {
                samplesSinceLastHop = 0
                copyChronologicalWindow(snapshot)
                onWindowReady(snapshot)
            }
        }
    }

    private fun copyChronologicalWindow(dest: FloatArray) {
        val tailLen = windowSize - writePos
        System.arraycopy(buffer, writePos, dest, 0, tailLen)
        if (writePos > 0) {
            System.arraycopy(buffer, 0, dest, tailLen, writePos)
        }
    }

    /** Computes RMS energy for the Silence Gate (VAD). */
    fun computeRms(window: FloatArray): Float {
        var sumSq = 0.0
        for (s in window) {
            sumSq += s * s
        }
        return sqrt(sumSq / window.size).toFloat()
    }

    @Synchronized
    fun reset() {
        buffer.fill(0f)
        snapshot.fill(0f)
        writePos = 0
        totalWritten = 0L
        samplesSinceLastHop = 0
    }
}