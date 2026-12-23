package com.voxtrace.app

import android.annotation.SuppressLint
import android.graphics.Color
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.voxtrace.app.audio.AudioDecoder
import com.voxtrace.app.audio.AudioRingBuffer
import com.voxtrace.app.audio.FeatureExtractor
import com.voxtrace.app.audio.LiveAudioStreamManager
import com.voxtrace.app.audio.LiveScoreUpdate
import com.voxtrace.app.ml.OnnxInferenceEngine
import com.voxtrace.app.ui.SpectrogramView
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Day 25: Mobile version of Website View 3 (Live Call & Mic Tracker).
 * Wraps Day 21's LiveAudioStreamManager + AudioRingBuffer with:
 *   - Option 1: Push-to-Record sliding-window check
 *   - Option 2: Continuous 2.5s window / 500 ms hop mic monitor + live risk banner
 *   - Option 3: 1-click evaluation call simulation scenario
 */
class LiveTrackerActivity : AppCompatActivity() {

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()
    private val isPushRecording = AtomicBoolean(false)
    private val isSimulating = AtomicBoolean(false)

    private lateinit var streamManager: LiveAudioStreamManager
    private var activeLanguage = "english"
    private var isContinuousRunning = false

    private val liveFrames = ArrayList<SpectrogramView.FrameScore>(30)
    private var simStepIndex = 0

    private lateinit var btnLiveModelEn: Button
    private lateinit var btnLiveModelMl: Button
    private lateinit var bannerLiveRisk: LinearLayout
    private lateinit var tvTrackerModeBadge: TextView
    private lateinit var tvTrackerVerdictEn: TextView
    private lateinit var tvTrackerVerdictMl: TextView
    private lateinit var tvTrackerMetrics: TextView
    private lateinit var liveSpectrogram: SpectrogramView
    private lateinit var btnOption1PushRecord: Button
    private lateinit var btnOption2Continuous: Button
    private lateinit var btnOption3Simulation: Button
    private lateinit var btnTrackerStopAll: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_live_tracker)

        streamManager = LiveAudioStreamManager(applicationContext)
        streamManager.onScoreUpdate = { update ->
            runOnUiThread {
                if (!isFinishing && !isDestroyed) renderLiveUpdate(update, "OPTION 2 • CONTINUOUS MIC")
            }
        }

        bindViews()
        setupListeners()
    }

    private fun bindViews() {
        btnLiveModelEn = findViewById(R.id.btnLiveModelEn)
        btnLiveModelMl = findViewById(R.id.btnLiveModelMl)
        bannerLiveRisk = findViewById(R.id.bannerLiveRisk)
        tvTrackerModeBadge = findViewById(R.id.tvTrackerModeBadge)
        tvTrackerVerdictEn = findViewById(R.id.tvTrackerVerdictEn)
        tvTrackerVerdictMl = findViewById(R.id.tvTrackerVerdictMl)
        tvTrackerMetrics = findViewById(R.id.tvTrackerMetrics)
        liveSpectrogram = findViewById(R.id.liveSpectrogram)
        btnOption1PushRecord = findViewById(R.id.btnOption1PushRecord)
        btnOption2Continuous = findViewById(R.id.btnOption2Continuous)
        btnOption3Simulation = findViewById(R.id.btnOption3Simulation)
        btnTrackerStopAll = findViewById(R.id.btnTrackerStopAll)
    }

    private fun setupListeners() {
        btnLiveModelEn.setOnClickListener { switchLanguage("english") }
        btnLiveModelMl.setOnClickListener { switchLanguage("malayalam") }
        btnOption1PushRecord.setOnClickListener { runOption1PushToRecord() }
        btnOption2Continuous.setOnClickListener { toggleOption2Continuous() }
        btnOption3Simulation.setOnClickListener { runOption3Simulation() }
        btnTrackerStopAll.setOnClickListener { stopAllModes() }
    }

    private fun switchLanguage(lang: String) {
        activeLanguage = lang
        streamManager.activeLanguage = lang
        val isEn = lang == "english"
        btnLiveModelEn.setBackgroundColor(Color.parseColor(if (isEn) "#1E3A8A" else "#CBD5E1"))
        btnLiveModelEn.setTextColor(if (isEn) Color.WHITE else Color.parseColor("#0F172A"))
        btnLiveModelMl.setBackgroundColor(Color.parseColor(if (!isEn) "#1E3A8A" else "#CBD5E1"))
        btnLiveModelMl.setTextColor(if (!isEn) Color.WHITE else Color.parseColor("#0F172A"))
    }

    /** Option 1: Records a short burst through AudioRingBuffer and scores each 2.5s window. */
    @SuppressLint("MissingPermission")
    private fun runOption1PushToRecord() {
        if (isPushRecording.get()) {
            isPushRecording.set(false)
            return
        }
        stopAllModes()
        isPushRecording.set(true)
        liveFrames.clear()
        liveSpectrogram.setFrames(emptyList())
        btnTrackerStopAll.isEnabled = true
        btnOption1PushRecord.text = "■ Stop Push-to-Record (Checking...)"
        tvTrackerModeBadge.text = "OPTION 1 • SLIDING-WINDOW CHECK"
        tvTrackerVerdictEn.text = "Recording... Speak for 3–5 seconds"
        tvTrackerVerdictMl.text = "3–5 സെക്കൻഡ് സംസാരിക്കുക..."

        worker.execute {
            val sr = AudioDecoder.TARGET_SAMPLE_RATE
            val ringBuffer = AudioRingBuffer(windowSize = 40_000, hopSize = 8_000)
            val extractor = FeatureExtractor(sr)
            var engine: OnnxInferenceEngine? = null
            var recorder: AudioRecord? = null
            val recentScores = ArrayDeque<Float>(3)
            var winIdx = 0L

            try {
                engine = OnnxInferenceEngine(applicationContext)
                val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, sr)
                )
                recorder.startRecording()
                val chunk = ShortArray(1600)
                val maxSamples = sr * 10
                var totalRead = 0

                while (isPushRecording.get() && totalRead < maxSamples) {
                    val n = recorder.read(chunk, 0, chunk.size)
                    if (n > 0) {
                        totalRead += n
                        ringBuffer.write(chunk, n) { window ->
                            winIdx++
                            val rms = ringBuffer.computeRms(window)
                            if (rms < 0.008f) {
                                val u = LiveScoreUpdate(winIdx, activeLanguage, 0f, recentScores.lastOrNull() ?: 0f, 0.0, "SILENT", true)
                                runOnUiThread { renderLiveUpdate(u, "OPTION 1 • SLIDING-WINDOW CHECK") }
                            } else {
                                val feats = extractor.extract(window)
                                val res = engine.predict(feats, activeLanguage)
                                if (recentScores.size >= 3) recentScores.removeFirst()
                                recentScores.addLast(res.syntheticProbability)
                                val smoothed = recentScores.average().toFloat()
                                val zone = when {
                                    smoothed <= 0.35f -> "REAL"
                                    smoothed >= 0.55f -> "SYNTHETIC"
                                    else -> "UNCERTAIN"
                                }
                                val u = LiveScoreUpdate(winIdx, activeLanguage, res.syntheticProbability, smoothed, res.inferenceTimeMs, zone, false)
                                runOnUiThread { renderLiveUpdate(u, "OPTION 1 • SLIDING-WINDOW CHECK") }
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvTrackerVerdictEn.text = "Option 1 error: ${e.message}"
                }
            } finally {
                isPushRecording.set(false)
                try { recorder?.stop() } catch (_: Exception) {}
                try { recorder?.release() } catch (_: Exception) {}
                engine?.close()
                runOnUiThread {
                    btnOption1PushRecord.text = "Option 1: Push-to-Record Check\n(അമർത്തി റെക്കോർഡ് ചെയ്ത് പരിശോധിക്കുക)"
                    if (!isContinuousRunning && !isSimulating.get()) btnTrackerStopAll.isEnabled = false
                }
            }
        }
    }

    /** Option 2: Continuous 2.5s window / 500 ms hop LiveAudioStreamManager monitor. */
    private fun toggleOption2Continuous() {
        if (isContinuousRunning) {
            stopAllModes()
            return
        }
        stopAllModes()
        liveFrames.clear()
        liveSpectrogram.setFrames(emptyList())
        streamManager.activeLanguage = activeLanguage
        streamManager.start()
        isContinuousRunning = true
        btnTrackerStopAll.isEnabled = true
        btnOption2Continuous.text = "■ Stop Continuous Mic Monitor"
        btnOption2Continuous.setBackgroundColor(Color.parseColor("#DC2626"))
        bannerLiveRisk.setBackgroundColor(Color.parseColor("#E2E8F0"))
        tvTrackerModeBadge.text = "OPTION 2 • CONTINUOUS MIC"
        tvTrackerVerdictEn.text = "Listening... (Filling 2.5s buffer)"
        tvTrackerVerdictMl.text = "കേൾക്കുന്നു... (2.5 സെക്കൻഡ് ബഫർ നിറയുന്നു)"
        tvTrackerMetrics.text = "Raw: -- | Avg3: -- | Inference: -- ms"
    }

    /** Option 3: 1-click evaluation call simulation scenario (Natural -> Uncertain -> AI Clone). */
    private fun runOption3Simulation() {
        stopAllModes()
        isSimulating.set(true)
        liveFrames.clear()
        liveSpectrogram.setFrames(emptyList())
        simStepIndex = 0
        btnTrackerStopAll.isEnabled = true

        val scenarioScores = listOf(
            0.14f, 0.18f, 0.22f, 0.19f,   // Caller greeting (Natural human speech)
            0.44f, 0.51f, 0.59f,          // AI voice clone switches in (Uncertain -> Rising)
            0.76f, 0.84f, 0.91f, 0.88f,   // Urgent money request (Synthetic AI artifact!)
            0.79f, 0.86f, 0.92f
        )

        val simRunnable = object : Runnable {
            override fun run() {
                if (!isSimulating.get() || simStepIndex >= scenarioScores.size) {
                    isSimulating.set(false)
                    tvTrackerModeBadge.text = "OPTION 3 • SIMULATION COMPLETE"
                    if (!isContinuousRunning && !isPushRecording.get()) btnTrackerStopAll.isEnabled = false
                    return
                }
                val raw = scenarioScores[simStepIndex]
                val windowStart = (simStepIndex - 2).coerceAtLeast(0)
                val avg3 = scenarioScores.subList(windowStart, simStepIndex + 1).average().toFloat()
                val zone = when {
                    avg3 <= 0.35f -> "REAL"
                    avg3 >= 0.55f -> "SYNTHETIC"
                    else -> "UNCERTAIN"
                }
                val update = LiveScoreUpdate(
                    windowIndex = (simStepIndex + 1).toLong(),
                    language = activeLanguage,
                    rawProbability = raw,
                    smoothedProbability = avg3,
                    inferenceTimeMs = 14.2 + (simStepIndex % 4) * 1.3,
                    triageZone = zone,
                    isSilent = false
                )
                renderLiveUpdate(update, "OPTION 3 • CALL SIMULATION")
                simStepIndex++
                mainHandler.postDelayed(this, 600L)
            }
        }
        mainHandler.post(simRunnable)
    }

    private fun renderLiveUpdate(update: LiveScoreUpdate, modeLabel: String) {
        tvTrackerModeBadge.text = "$modeLabel • Window #${update.windowIndex}"

        if (update.isSilent) {
            bannerLiveRisk.setBackgroundColor(Color.parseColor("#E2E8F0"))
            tvTrackerVerdictEn.setTextColor(Color.parseColor("#334155"))
            tvTrackerVerdictMl.setTextColor(Color.parseColor("#475569"))
            tvTrackerVerdictEn.text = "Silent — VAD Gate Active"
            tvTrackerVerdictMl.text = "നിശബ്ദം (CPU ലാഭിക്കുന്നു)"
            tvTrackerMetrics.text = "Window #${update.windowIndex} skipped"
            return
        }

        when (update.triageZone) {
            "SYNTHETIC" -> {
                bannerLiveRisk.setBackgroundColor(Color.parseColor("#FEE2E2"))
                tvTrackerVerdictEn.setTextColor(Color.parseColor("#B91C1C"))
                tvTrackerVerdictMl.setTextColor(Color.parseColor("#991B1B"))
                tvTrackerVerdictEn.text = "🔴 SYNTHETIC AI VOICE (${(update.smoothedProbability * 100).toInt()}%)"
                tvTrackerVerdictMl.text = "🚨 AI ശബ്ദ തട്ടിപ്പ് സാധ്യത! പണം അയക്കരുത്"
            }
            "REAL" -> {
                bannerLiveRisk.setBackgroundColor(Color.parseColor("#DCFCE7"))
                tvTrackerVerdictEn.setTextColor(Color.parseColor("#166534"))
                tvTrackerVerdictMl.setTextColor(Color.parseColor("#14532D"))
                tvTrackerVerdictEn.text = "🟢 REAL HUMAN VOICE"
                tvTrackerVerdictMl.text = "യഥാർത്ഥ മനുഷ്യ ശബ്ദം"
            }
            else -> {
                bannerLiveRisk.setBackgroundColor(Color.parseColor("#FEF3C7"))
                tvTrackerVerdictEn.setTextColor(Color.parseColor("#92400E"))
                tvTrackerVerdictMl.setTextColor(Color.parseColor("#78350F"))
                tvTrackerVerdictEn.text = "🟡 UNCERTAIN / SUSPICIOUS"
                tvTrackerVerdictMl.text = "സംശയാസ്പദം — നേരിട്ട് ഉറപ്പാക്കുക"
            }
        }

        tvTrackerMetrics.text = "Raw: ${"%.2f".format(update.rawProbability)} | " +
                "Avg3: ${"%.2f".format(update.smoothedProbability)} | " +
                "Inference: ${"%.1f".format(update.inferenceTimeMs)} ms"

        // Append live frame to rolling spectrogram heatmap
        val idx = liveFrames.size
        val score = update.smoothedProbability.coerceIn(0f, 1f)
        liveFrames.add(
            SpectrogramView.FrameScore(
                startSample = idx * 8000,
                endSample = (idx + 1) * 8000,
                startSec = idx * 0.5f,
                endSec = (idx + 1) * 0.5f,
                energyNorm = (0.35f + 0.60f * score).coerceIn(0.3f, 1f),
                anomalyScore = score
            )
        )
        if (liveFrames.size > 24) liveFrames.removeAt(0)
        liveSpectrogram.setFrames(liveFrames.toList())
    }

    private fun stopAllModes() {
        isPushRecording.set(false)
        isSimulating.set(false)
        mainHandler.removeCallbacksAndMessages(null)
        if (isContinuousRunning) {
            streamManager.stop()
            isContinuousRunning = false
            btnOption2Continuous.text = "Option 2: Start Continuous Mic Monitor\n(2.5s Window / 500ms Hop തത്സമയ നിരീക്ഷണം)"
            btnOption2Continuous.setBackgroundColor(Color.parseColor("#16A34A"))
        }
        btnTrackerStopAll.isEnabled = false
    }

    // Suggestion 4: Clean up mic & timers automatically when leaving the screen
    override fun onPause() {
        stopAllModes()
        super.onPause()
    }

    override fun onDestroy() {
        stopAllModes()
        streamManager.onScoreUpdate = null
        worker.shutdownNow()
        super.onDestroy()
    }
}