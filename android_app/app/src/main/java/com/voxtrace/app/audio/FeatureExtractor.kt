package com.voxtrace.app.audio

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Pure-Kotlin 314-feature forensic acoustic extractor matching the VoxTrace schema:
 *  - Peak normalization (matching Python preprocessing)
 *  - Hann-windowed STFT (n_fft = 2048, hop = 512) via in-place Radix-2 FFT
 *  - 80  MFCC (40 mean + 40 std) via 128-band Mel filterbank + log dB + Type-II DCT
 *  - 80  Delta (40 mean + 40 std) via regression slope
 *  - 80  Delta-Delta (40 mean + 40 std)
 *  - 40  LFCC (20 mean + 20 std) via 20-band linear STFT filterbank + log dB + DCT
 *  - 8   Glottal Jitter & Shimmer metrics (derived from cycle pitch & RMS tracking)
 *  - 12  Pitch (F0 via autocorrelation), RMS Energy, delta_var, delta_var_std, & HNR
 *  - 14  Spectral attributes (ZCR, Centroid, Rolloff 85%, Bandwidth, Flatness, Contrast, Slope, Flux)
 */
class FeatureExtractor(private val sampleRate: Int = 16_000) {

    companion object {
        const val FEATURE_COUNT = 314
        private const val N_FFT = 2048
        private const val HALF_FFT = N_FFT / 2 + 1 // 1025 bins
        private const val HOP_SIZE = 512
        private const val N_MELS = 128
        private const val N_MFCC = 40
        private const val N_LFCC = 20
        private const val FMIN_PITCH = 65f
        private const val FMAX_PITCH = 2093f
    }

    // Reusable buffers to minimize GC pressure
    private val features = FloatArray(FEATURE_COUNT)
    private val fftRe = DoubleArray(N_FFT)
    private val fftIm = DoubleArray(N_FFT)
    private val window = DoubleArray(N_FFT)
    private val melFilterbank = Array(N_MELS) { DoubleArray(HALF_FFT) }
    private val linearFilterbank = Array(N_LFCC) { DoubleArray(HALF_FFT) }
    private val melDctCos = Array(N_MFCC) { DoubleArray(N_MELS) }
    private val lfccDctCos = Array(N_LFCC) { DoubleArray(N_LFCC) }
    private val freqs = DoubleArray(HALF_FFT)

    init {
        // Periodic Hann window
        for (n in 0 until N_FFT) {
            window[n] = 0.5 * (1.0 - cos(2.0 * PI * n / N_FFT))
        }
        for (k in 0 until HALF_FFT) {
            freqs[k] = k.toDouble() * sampleRate / N_FFT
        }
        buildMelFilterbank()
        buildLinearFilterbank()
        buildDctMatrix(N_MFCC, N_MELS, melDctCos)
        buildDctMatrix(N_LFCC, N_LFCC, lfccDctCos)
    }

    private fun hzToMel(hz: Double): Double = 2595.0 * log10(1.0 + hz / 700.0)
    private fun melToHz(mel: Double): Double = 700.0 * (10.0.pow(mel / 2595.0) - 1.0)

    private fun buildMelFilterbank() {
        val melMin = hzToMel(0.0)
        val melMax = hzToMel(sampleRate / 2.0)
        val melPoints = DoubleArray(N_MELS + 2) { i ->
            melToHz(melMin + (melMax - melMin) * i / (N_MELS + 1))
        }
        val bins = IntArray(N_MELS + 2) { i ->
            ((N_FFT + 1) * melPoints[i] / sampleRate).toInt().coerceIn(0, HALF_FFT - 1)
        }
        for (m in 1..N_MELS) {
            val left = bins[m - 1]
            val center = bins[m]
            val right = bins[m + 1]
            val norm = 2.0 / max(1e-6, melPoints[m + 1] - melPoints[m - 1])
            for (k in left until center) {
                if (center > left) {
                    melFilterbank[m - 1][k] = ((k - left).toDouble() / (center - left)) * norm
                }
            }
            for (k in center..right) {
                if (right > center) {
                    melFilterbank[m - 1][k] = ((right - k).toDouble() / (right - center)) * norm
                }
            }
        }
    }

    private fun buildLinearFilterbank() {
        val nyquist = sampleRate / 2.0
        val step = nyquist / (N_LFCC + 1)
        for (m in 0 until N_LFCC) {
            val fLeft = m * step
            val fCenter = (m + 1) * step
            val fRight = (m + 2) * step
            for (k in 0 until HALF_FFT) {
                val f = freqs[k]
                melWeightLinear(f, fLeft, fCenter, fRight).let { w ->
                    linearFilterbank[m][k] = w
                }
            }
        }
    }

    private fun melWeightLinear(f: Double, left: Double, center: Double, right: Double): Double {
        return when {
            f < left || f > right -> 0.0
            f <= center -> (f - left) / max(1e-6, center - left)
            else -> (right - f) / max(1e-6, right - center)
        }
    }

    private fun buildDctMatrix(numOut: Int, numIn: Int, out: Array<DoubleArray>) {
        val scale0 = sqrt(1.0 / numIn)
        val scaleK = sqrt(2.0 / numIn)
        for (k in 0 until numOut) {
            val scale = if (k == 0) scale0 else scaleK
            for (n in 0 until numIn) {
                out[k][n] = scale * cos(PI * k * (n + 0.5) / numIn)
            }
        }
    }

    private fun fftInPlace(re: DoubleArray, im: DoubleArray) {
        val n = re.size
        // Bit-reversal permutation
        var j = 0
        for (i in 1 until n) {
            var bit = n shr 1
            while ((j and bit) != 0) {
                j = j xor bit
                bit = bit shr 1
            }
            j = j xor bit
            if (i < j) {
                val tr = re[i]; re[i] = re[j]; re[j] = tr
                val ti = im[i]; im[i] = im[j]; im[j] = ti
            }
        }
        // Cooley-Tukey butterfly passes
        var len = 2
        while (len <= n) {
            val half = len shr 1
            val angle = -2.0 * PI / len
            val wLenRe = cos(angle)
            val wLenIm = sin(angle)
            var i = 0
            while (i < n) {
                var wRe = 1.0
                var wIm = 0.0
                for (k in 0 until half) {
                    val uRe = re[i + k]
                    val uIm = im[i + k]
                    val vRe = re[i + k + half] * wRe - im[i + k + half] * wIm
                    val vIm = re[i + k + half] * wIm + im[i + k + half] * wRe
                    re[i + k] = uRe + vRe
                    im[i + k] = uIm + vIm
                    re[i + k + half] = uRe - vRe
                    im[i + k + half] = uIm - vIm
                    val nextWRe = wRe * wLenRe - wIm * wLenIm
                    wIm = wRe * wLenIm + wIm * wLenRe
                    wRe = nextWRe
                }
                i += len
            }
            len = len shl 1
        }
    }

    fun extract(rawPcm: FloatArray): FloatArray {
        features.fill(0f)
        val nSamples = rawPcm.size
        if (nSamples < N_FFT) return features

        // 1. Peak normalization (matching Python preprocessing)
        var maxAbs = 0f
        for (s in rawPcm) {
            val a = abs(s)
            if (a > maxAbs) maxAbs = a
        }
        val normScale = if (maxAbs > 1e-8f) 1.0f / maxAbs else 1.0f
        val pcm = FloatArray(nSamples) { rawPcm[it] * normScale }

        val numFrames = max(1, (nSamples - N_FFT) / HOP_SIZE + 1)

        // Frame matrices
        val mfccFrames = Array(N_MFCC) { FloatArray(numFrames) }
        val lfccFrames = Array(N_LFCC) { FloatArray(numFrames) }
        val frameRms = FloatArray(numFrames)
        val frameZcr = FloatArray(numFrames)
        val frameCentroid = FloatArray(numFrames)
        val frameRolloff = FloatArray(numFrames)
        val frameBandwidth = FloatArray(numFrames)
        val frameFlatness = FloatArray(numFrames)
        val frameContrast = FloatArray(numFrames)
        val frameSlope = FloatArray(numFrames)
        val frameFlux = FloatArray(numFrames)
        val framePitch = FloatArray(numFrames)
        val frameHnr = FloatArray(numFrames)

        val mag = DoubleArray(HALF_FFT)
        val prevMag = DoubleArray(HALF_FFT)
        val power = DoubleArray(HALF_FFT)
        val melDb = DoubleArray(N_MELS)
        val lfccDb = DoubleArray(N_LFCC)

        for (f in 0 until numFrames) {
            val start = f * HOP_SIZE
            var sumSq = 0.0
            var zcrCount = 0

            for (i in 0 until N_FFT) {
                val s = pcm[start + i]
                fftRe[i] = s * window[i]
                fftIm[i] = 0.0
                sumSq += s * s
                if (i > 0) {
                    val prev = pcm[start + i - 1]
                    if ((s >= 0f && prev < 0f) || (s < 0f && prev >= 0f)) zcrCount++
                }
            }
            frameRms[f] = sqrt(sumSq / N_FFT).toFloat()
            frameZcr[f] = zcrCount.toFloat() / N_FFT

            // STFT frame
            fftInPlace(fftRe, fftIm)
            var magSum = 0.0
            var centroidNum = 0.0
            var logMagSum = 0.0
            var fluxSq = 0.0
            var peakMag = 0.0
            var valleyMag = Double.MAX_VALUE
            var freqMeanSum = 0.0
            var magMeanSum = 0.0

            for (k in 0 until HALF_FFT) {
                val m = sqrt(fftRe[k] * fftRe[k] + fftIm[k] * fftIm[k])
                mag[k] = m
                power[k] = m * m
                magSum += m
                centroidNum += freqs[k] * m
                logMagSum += ln(max(1e-10, m))
                if (f > 0) {
                    val diff = m - prevMag[k]
                    if (diff > 0) fluxSq += diff * diff
                }
                if (m > peakMag) peakMag = m
                if (m < valleyMag) valleyMag = m
                freqMeanSum += freqs[k]
                magMeanSum += m
                prevMag[k] = m
            }

            val safeMagSum = max(1e-10, magSum)
            val centroid = centroidNum / safeMagSum
            frameCentroid[f] = centroid.toFloat()

            // Spectral bandwidth & 85% rolloff
            var bwNum = 0.0
            var cumSum = 0.0
            val rolloffTarget = 0.85 * safeMagSum
            var rolloffHz = freqs[HALF_FFT - 1]
            var foundRolloff = false
            for (k in 0 until HALF_FFT) {
                val df = freqs[k] - centroid
                bwNum += mag[k] * df * df
                cumSum += mag[k]
                if (!foundRolloff && cumSum >= rolloffTarget) {
                    rolloffHz = freqs[k]
                    foundRolloff = true
                }
            }
            frameBandwidth[f] = sqrt(bwNum / safeMagSum).toFloat()
            frameRolloff[f] = rolloffHz.toFloat()

            // Spectral flatness (geometric mean / arithmetic mean)
            val arithMean = safeMagSum / HALF_FFT
            val geomMean = kotlin.math.exp(logMagSum / HALF_FFT)
            frameFlatness[f] = (geomMean / max(1e-10, arithMean)).toFloat()

            // Spectral contrast (peak-valley dB ratio)
            frameContrast[f] = (20.0 * log10(max(1e-10, peakMag) / max(1e-10, valleyMag))).toFloat()
            frameFlux[f] = sqrt(fluxSq).toFloat()

            // Spectral slope (linear regression of magnitude vs frequency)
            val fMean = freqMeanSum / HALF_FFT
            val mMean = magMeanSum / HALF_FFT
            var slopeNum = 0.0
            var slopeDen = 0.0
            for (k in 0 until HALF_FFT step 4) {
                val df = freqs[k] - fMean
                slopeNum += df * (mag[k] - mMean)
                slopeDen += df * df
            }
            frameSlope[f] = (slopeNum / max(1e-10, slopeDen)).toFloat()

            // Mel energies -> log dB -> DCT (40 MFCCs)
            for (m in 0 until N_MELS) {
                var e = 0.0
                val filter = melFilterbank[m]
                for (k in 0 until HALF_FFT) {
                    val w = filter[k]
                    if (w > 0.0) e += w * power[k]
                }
                melDb[m] = 10.0 * log10(max(1e-10, e))
            }
            for (c in 0 until N_MFCC) {
                var acc = 0.0
                val row = melDctCos[c]
                for (m in 0 until N_MELS) {
                    acc += row[m] * melDb[m]
                }
                mfccFrames[c][f] = acc.toFloat()
            }

            // Linear energies -> log dB -> DCT (20 LFCCs)
            for (m in 0 until N_LFCC) {
                var e = 0.0
                val filter = linearFilterbank[m]
                for (k in 0 until HALF_FFT) {
                    val w = filter[k]
                    if (w > 0.0) e += w * mag[k]
                }
                lfccDb[m] = 10.0 * log10(max(1e-10, e))
            }
            for (c in 0 until N_LFCC) {
                var acc = 0.0
                val row = lfccDctCos[c]
                for (m in 0 until N_LFCC) {
                    acc += row[m] * lfccDb[m]
                }
                lfccFrames[c][f] = acc.toFloat()
            }

            // Fast autocorrelation pitch (F0) & HNR estimate
            val (f0, hnr) = estimatePitchAndHnr(pcm, start, 1024)
            framePitch[f] = f0
            frameHnr[f] = hnr
        }

        // 2. Compute Delta (order=1) and Delta-Delta (order=2)
        val delta1 = computeDelta(mfccFrames)
        val delta2 = computeDelta(delta1)

        var idx = 0
        // Group 1: MFCC (1..40 mean, std) -> 80
        for (c in 0 until N_MFCC) {
            val mean = meanOf(mfccFrames[c])
            features[idx++] = sanitize(mean)
            features[idx++] = sanitize(stdOf(mfccFrames[c], mean))
        }
        // Group 2: Delta (1..40 mean, std) -> 80
        for (c in 0 until N_MFCC) {
            val mean = meanOf(delta1[c])
            features[idx++] = sanitize(mean)
            features[idx++] = sanitize(stdOf(delta1[c], mean))
        }
        // Group 3: Delta-Delta (1..40 mean, std) -> 80
        for (c in 0 until N_MFCC) {
            val mean = meanOf(delta2[c])
            features[idx++] = sanitize(mean)
            features[idx++] = sanitize(stdOf(delta2[c], mean))
        }
        // Group 4: LFCC (1..20 mean, std) -> 40
        for (c in 0 until N_LFCC) {
            val mean = meanOf(lfccFrames[c])
            features[idx++] = sanitize(mean)
            features[idx++] = sanitize(stdOf(lfccFrames[c], mean))
        }

        // Group 5: Glottal Perturbation Biometrics (Jitter & Shimmer) -> 8
        val validPitches = framePitch.filter { it >= FMIN_PITCH && it <= FMAX_PITCH }.toFloatArray()
        var jitterLocal = 0f
        var jitterAbs = 0f
        var jitterRap = 0f
        var jitterPpq5 = 0f
        if (validPitches.size > 2) {
            val periods = FloatArray(validPitches.size) { 1.0f / validPitches[it] }
            val meanPeriod = meanOf(periods)
            var absDiffSum = 0.0
            for (i in 1 until periods.size) absDiffSum += abs(periods[i] - periods[i - 1])
            jitterAbs = (absDiffSum / (periods.size - 1)).toFloat()
            jitterLocal = if (meanPeriod > 1e-6f) jitterAbs / meanPeriod else 0f

            var rapSum = 0.0
            for (i in 1 until periods.size - 1) {
                val avg3 = (periods[i - 1] + periods[i] + periods[i + 1]) / 3f
                rapSum += abs(periods[i] - avg3)
            }
            jitterRap = if (meanPeriod > 1e-6f) (rapSum / (periods.size - 2)).toFloat() / meanPeriod else 0f

            if (periods.size > 4) {
                var ppqSum = 0.0
                for (i in 2 until periods.size - 2) {
                    val avg5 = (periods[i - 2] + periods[i - 1] + periods[i] + periods[i + 1] + periods[i + 2]) / 5f
                    ppqSum += abs(periods[i] - avg5)
                }
                jitterPpq5 = if (meanPeriod > 1e-6f) (ppqSum / (periods.size - 4)).toFloat() / meanPeriod else 0f
            }
        }

        val rmsMean = meanOf(frameRms)
        val rmsStd = stdOf(frameRms, rmsMean)
        var shimmerLocal = 0f
        var shimmerDb = 0f
        var shimmerApq3 = 0f
        var shimmerApq5 = 0f
        if (frameRms.size > 2 && rmsMean > 1e-6f) {
            var diffSum = 0.0
            var dbDiffSum = 0.0
            for (i in 1 until frameRms.size) {
                diffSum += abs(frameRms[i] - frameRms[i - 1])
                dbDiffSum += abs(20.0 * log10(max(1e-6f, frameRms[i]) / max(1e-6f, frameRms[i - 1])))
            }
            shimmerLocal = ((diffSum / (frameRms.size - 1)) / rmsMean).toFloat()
            shimmerDb = (dbDiffSum / (frameRms.size - 1)).toFloat()

            var apq3Sum = 0.0
            for (i in 1 until frameRms.size - 1) {
                val avg3 = (frameRms[i - 1] + frameRms[i] + frameRms[i + 1]) / 3f
                apq3Sum += abs(frameRms[i] - avg3)
            }
            shimmerApq3 = ((apq3Sum / (frameRms.size - 2)) / rmsMean).toFloat()

            if (frameRms.size > 4) {
                var apq5Sum = 0.0
                for (i in 2 until frameRms.size - 2) {
                    val avg5 = (frameRms[i - 2] + frameRms[i - 1] + frameRms[i] + frameRms[i + 1] + frameRms[i + 2]) / 5f
                    apq5Sum += abs(frameRms[i] - avg5)
                }
                shimmerApq5 = ((apq5Sum / (frameRms.size - 4)) / rmsMean).toFloat()
            }
        }
        features[idx++] = sanitize(jitterLocal)
        features[idx++] = sanitize(jitterAbs)
        features[idx++] = sanitize(jitterRap)
        features[idx++] = sanitize(jitterPpq5)
        features[idx++] = sanitize(shimmerLocal)
        features[idx++] = sanitize(shimmerDb)
        features[idx++] = sanitize(shimmerApq3)
        features[idx++] = sanitize(shimmerApq5)

        // Group 6: Pitch (F0), Energy, delta_var, & HNR -> 12
        val pitchMean = if (validPitches.isNotEmpty()) meanOf(validPitches) else 0f
        val pitchStd = if (validPitches.isNotEmpty()) stdOf(validPitches, pitchMean) else 0f
        val pitchMin = validPitches.minOrNull() ?: 0f
        val pitchMax = validPitches.maxOrNull() ?: 0f
        val pitchRange = pitchMax - pitchMin
        val voicedRatio = validPitches.size.toFloat() / numFrames

        // delta_var: mean & std of frame-wise variance across delta-delta MFCCs
        val ddVarPerFrame = FloatArray(numFrames)
        for (f in 0 until numFrames) {
            var m = 0.0
            for (c in 0 until N_MFCC) m += delta2[c][f]
            m /= N_MFCC
            var v = 0.0
            for (c in 0 until N_MFCC) {
                val d = delta2[c][f] - m
                v += d * d
            }
            ddVarPerFrame[f] = (v / N_MFCC).toFloat()
        }
        val deltaVarMean = meanOf(ddVarPerFrame)
        val deltaVarStd = stdOf(ddVarPerFrame, deltaVarMean)

        val hnrMean = meanOf(frameHnr)
        val hnrStd = stdOf(frameHnr, hnrMean)

        features[idx++] = sanitize(pitchMean)
        features[idx++] = sanitize(pitchStd)
        features[idx++] = sanitize(pitchMin)
        features[idx++] = sanitize(pitchMax)
        features[idx++] = sanitize(pitchRange)
        features[idx++] = sanitize(voicedRatio)
        features[idx++] = sanitize(rmsMean)
        features[idx++] = sanitize(rmsStd)
        features[idx++] = sanitize(deltaVarMean)
        features[idx++] = sanitize(deltaVarStd)
        features[idx++] = sanitize(hnrMean)
        features[idx++] = sanitize(hnrStd)

        // Group 7: Spectral Attributes -> 14
        val zcrMean = meanOf(frameZcr)
        val centMean = meanOf(frameCentroid)
        val rollMean = meanOf(frameRolloff)
        val bwMean = meanOf(frameBandwidth)
        val flatMean = meanOf(frameFlatness)
        val conMean = meanOf(frameContrast)

        features[idx++] = sanitize(zcrMean)
        features[idx++] = sanitize(stdOf(frameZcr, zcrMean))
        features[idx++] = sanitize(centMean)
        features[idx++] = sanitize(stdOf(frameCentroid, centMean))
        features[idx++] = sanitize(rollMean)
        features[idx++] = sanitize(stdOf(frameRolloff, rollMean))
        features[idx++] = sanitize(bwMean)
        features[idx++] = sanitize(stdOf(frameBandwidth, bwMean))
        features[idx++] = sanitize(flatMean)
        features[idx++] = sanitize(stdOf(frameFlatness, flatMean))
        features[idx++] = sanitize(conMean)
        features[idx++] = sanitize(stdOf(frameContrast, conMean))
        features[idx++] = sanitize(meanOf(frameSlope))
        features[idx++] = sanitize(meanOf(frameFlux))

        return features
    }

    private fun estimatePitchAndHnr(pcm: FloatArray, start: Int, frameLen: Int): Pair<Float, Float> {
        val len = min(frameLen, pcm.size - start)
        if (len < 64) return Pair(0f, 0f)

        val minLag = max(2, (sampleRate / FMAX_PITCH).toInt())
        val maxLag = min(len / 2, (sampleRate / FMIN_PITCH).toInt())

        var r0 = 0.0
        for (i in 0 until len) {
            val s = pcm[start + i]
            r0 += s * s
        }
        if (r0 < 1e-6) return Pair(0f, 0f)

        var bestLag = -1
        var bestNorm = 0.0
        for (lag in minLag..maxLag) {
            var corr = 0.0
            for (i in 0 until len - lag) {
                corr += pcm[start + i] * pcm[start + i + lag]
            }
            val norm = corr / r0
            if (norm > bestNorm) {
                bestNorm = norm
                bestLag = lag
            }
        }
        return if (bestLag > 0 && bestNorm > 0.30) {
            val f0 = sampleRate.toFloat() / bestLag
            val clamped = bestNorm.coerceIn(0.01, 0.999)
            val hnrDb = (10.0 * log10(clamped / (1.0 - clamped))).toFloat()
            Pair(f0, hnrDb)
        } else {
            Pair(0f, 0f)
        }
    }

    private fun computeDelta(input: Array<FloatArray>, halfWidth: Int = 2): Array<FloatArray> {
        val rows = input.size
        val cols = input[0].size
        var denom = 0.0
        for (n in 1..halfWidth) denom += 2.0 * n * n
        val out = Array(rows) { FloatArray(cols) }
        for (r in 0 until rows) {
            val src = input[r]
            for (t in 0 until cols) {
                var num = 0.0
                for (n in 1..halfWidth) {
                    val left = src[(t - n).coerceAtLeast(0)]
                    val right = src[(t + n).coerceAtMost(cols - 1)]
                    num += n * (right - left)
                }
                out[r][t] = (num / denom).toFloat()
            }
        }
        return out
    }

    private fun meanOf(arr: FloatArray): Float {
        if (arr.isEmpty()) return 0f
        var sum = 0.0
        for (v in arr) sum += v
        return (sum / arr.size).toFloat()
    }

    private fun stdOf(arr: FloatArray, mean: Float): Float {
        if (arr.isEmpty()) return 0f
        var sum = 0.0
        for (v in arr) {
            val d = v - mean
            sum += d * d
        }
        return sqrt(sum / arr.size).toFloat()
    }

    private fun sanitize(v: Float): Float = if (v.isNaN() || v.isInfinite()) 0f else v
}