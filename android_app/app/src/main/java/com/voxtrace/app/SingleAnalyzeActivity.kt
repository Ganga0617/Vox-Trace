package com.voxtrace.app

import android.annotation.SuppressLint
import android.graphics.Color
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.AudioTrack
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.voxtrace.app.audio.AudioDecoder
import com.voxtrace.app.audio.DecodedAudioClip
import com.voxtrace.app.audio.FeatureExtractor
import com.voxtrace.app.ml.OnnxInferenceEngine
import com.voxtrace.app.pdf.BsaReportExporter
import com.voxtrace.app.ui.SpectrogramView
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

class SingleAnalyzeActivity : AppCompatActivity() {

    private val worker = Executors.newSingleThreadExecutor()
    private val isRecording = AtomicBoolean(false)
    private var activeLanguage = "english"
    private var currentClip: DecodedAudioClip? = null
    private var currentAudioUri: Uri? = null
    private var currentFileName: String = "mic_recording.wav"
    private var loopTrack: AudioTrack? = null

    // Day 26: Cached result for PDF export
    private var lastProb: Float? = null
    private var lastInferMs: Double = 0.0
    private var lastFeatures: FloatArray? = null
    private var lastRationaleEn: String = ""
    private var lastExportedDossier: BsaReportExporter.ExportedDossier? = null

    private lateinit var btnSingleEn: Button
    private lateinit var btnSingleMl: Button
    private lateinit var btnSinglePickFile: Button
    private lateinit var btnSingleRecord: Button
    private lateinit var btnSinglePlay: Button
    private lateinit var btnSingleAnalyze: Button
    private lateinit var tvSingleStatus: TextView
    private lateinit var cardSingleResult: LinearLayout
    private lateinit var tvSingleVerdictEn: TextView
    private lateinit var tvSingleVerdictMl: TextView
    private lateinit var tvSingleConfidence: TextView
    private lateinit var tvSingleRationaleEn: TextView
    private lateinit var tvSingleRationaleMl: TextView
    private lateinit var spectrogramSingle: SpectrogramView
    private lateinit var btnSingleStopLoop: Button
    private lateinit var btnToggleBiometrics: Button
    private lateinit var tvSingleBiometrics: TextView
    private lateinit var btnSingleExportPdf: Button
    private lateinit var layoutSinglePdfActions: LinearLayout
    private lateinit var btnSingleOpenPdf: Button
    private lateinit var btnSingleSharePdf: Button

    private val pickAudioLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) decodeSelectedUri(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_single_analyze)

        btnSingleEn = findViewById(R.id.btnSingleEn)
        btnSingleMl = findViewById(R.id.btnSingleMl)
        btnSinglePickFile = findViewById(R.id.btnSinglePickFile)
        btnSingleRecord = findViewById(R.id.btnSingleRecord)
        btnSinglePlay = findViewById(R.id.btnSinglePlay)
        btnSingleAnalyze = findViewById(R.id.btnSingleAnalyze)
        tvSingleStatus = findViewById(R.id.tvSingleStatus)
        cardSingleResult = findViewById(R.id.cardSingleResult)
        tvSingleVerdictEn = findViewById(R.id.tvSingleVerdictEn)
        tvSingleVerdictMl = findViewById(R.id.tvSingleVerdictMl)
        tvSingleConfidence = findViewById(R.id.tvSingleConfidence)
        tvSingleRationaleEn = findViewById(R.id.tvSingleRationaleEn)
        tvSingleRationaleMl = findViewById(R.id.tvSingleRationaleMl)
        spectrogramSingle = findViewById(R.id.spectrogramSingle)
        btnSingleStopLoop = findViewById(R.id.btnSingleStopLoop)
        btnToggleBiometrics = findViewById(R.id.btnToggleBiometrics)
        tvSingleBiometrics = findViewById(R.id.tvSingleBiometrics)
        btnSingleExportPdf = findViewById(R.id.btnSingleExportPdf)
        layoutSinglePdfActions = findViewById(R.id.layoutSinglePdfActions)
        btnSingleOpenPdf = findViewById(R.id.btnSingleOpenPdf)
        btnSingleSharePdf = findViewById(R.id.btnSingleSharePdf)

        btnSingleEn.setOnClickListener { switchLanguage("english") }
        btnSingleMl.setOnClickListener { switchLanguage("malayalam") }
        btnSinglePickFile.setOnClickListener { pickAudioLauncher.launch("audio/*") }
        btnSingleRecord.setOnClickListener { toggleRecording() }
        btnSinglePlay.setOnClickListener { playCurrentClip() }
        btnSingleAnalyze.setOnClickListener { analyzeCurrentClip() }
        btnSingleStopLoop.setOnClickListener {
            stopLoopPlayback()
            spectrogramSingle.clearSelection()
        }
        spectrogramSingle.onSegmentTapped = { frame ->
            if (frame == null) stopLoopPlayback() else startLoopPlayback(frame)
        }
        btnToggleBiometrics.setOnClickListener {
            val showing = tvSingleBiometrics.visibility == View.VISIBLE
            tvSingleBiometrics.visibility = if (showing) View.GONE else View.VISIBLE
            btnToggleBiometrics.text = if (showing) "▼ Show Biometrics Breakdown" else "▲ Hide Biometrics Breakdown"
        }

        // Day 26: PDF Export, Open, and Share listeners
        btnSingleExportPdf.setOnClickListener { exportPdfDossier() }
        btnSingleOpenPdf.setOnClickListener {
            lastExportedDossier?.let { BsaReportExporter.openPdf(this, it.file) }
        }
        btnSingleSharePdf.setOnClickListener {
            lastExportedDossier?.let { BsaReportExporter.sharePdf(this, it.file, it.caseId) }
        }
    }

    private fun switchLanguage(lang: String) {
        activeLanguage = lang
        val isEn = lang == "english"
        btnSingleEn.setBackgroundColor(Color.parseColor(if (isEn) "#1E3A8A" else "#CBD5E1"))
        btnSingleEn.setTextColor(if (isEn) Color.WHITE else Color.parseColor("#0F172A"))
        btnSingleMl.setBackgroundColor(Color.parseColor(if (!isEn) "#1E3A8A" else "#CBD5E1"))
        btnSingleMl.setTextColor(if (!isEn) Color.WHITE else Color.parseColor("#0F172A"))
    }

    private fun decodeSelectedUri(uri: Uri) {
        stopLoopPlayback()
        tvSingleStatus.text = "Decoding audio in memory..."
        lastExportedDossier = null
        layoutSinglePdfActions.visibility = View.GONE
        worker.execute {
            try {
                val clip = AudioDecoder.decodeUri(applicationContext, uri)
                currentClip = clip
                currentAudioUri = uri
                currentFileName = BsaReportExporter.resolveDisplayName(applicationContext, uri, "uploaded_audio.wav")
                runOnUiThread {
                    tvSingleStatus.text = clip.qualityMessage
                    btnSinglePlay.isEnabled = true
                    btnSingleAnalyze.isEnabled = true
                    cardSingleResult.visibility = View.GONE
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvSingleStatus.text = "Error: ${e.message}"
                    btnSinglePlay.isEnabled = false
                    btnSingleAnalyze.isEnabled = false
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun toggleRecording() {
        stopLoopPlayback()
        if (isRecording.get()) {
            isRecording.set(false)
            btnSingleRecord.text = "🎤 Record Clip"
            return
        }
        isRecording.set(true)
        btnSingleRecord.text = "■ Stop Recording"
        tvSingleStatus.text = "Recording... tap Stop when finished."
        lastExportedDossier = null
        layoutSinglePdfActions.visibility = View.GONE
        worker.execute {
            val sr = AudioDecoder.TARGET_SAMPLE_RATE
            val collected = ArrayList<Float>(sr * 10)
            val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            var recorder: AudioRecord? = null
            try {
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sr,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    maxOf(minBuf, sr)
                )
                recorder.startRecording()
                val buf = ShortArray(1600)
                while (isRecording.get() && collected.size < sr * AudioDecoder.MAX_DURATION_SEC) {
                    val n = recorder.read(buf, 0, buf.size)
                    if (n > 0) {
                        for (i in 0 until n) collected.add(buf[i] / 32768.0f)
                    }
                }
                val clip = AudioDecoder.fromPcmBuffer(collected.toFloatArray())
                currentClip = clip
                currentAudioUri = null
                currentFileName = "mic_recording_${System.currentTimeMillis() / 1000}.wav"
                runOnUiThread {
                    btnSingleRecord.text = "🎤 Record Clip"
                    tvSingleStatus.text = clip.qualityMessage
                    btnSinglePlay.isEnabled = true
                    btnSingleAnalyze.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    btnSingleRecord.text = "🎤 Record Clip"
                    tvSingleStatus.text = "Recording error: ${e.message}"
                }
            } finally {
                isRecording.set(false)
                try { recorder?.stop() } catch (_: Exception) {}
                try { recorder?.release() } catch (_: Exception) {}
            }
        }
    }

    private fun playCurrentClip() {
        stopLoopPlayback()
        val clip = currentClip ?: return
        worker.execute {
            try {
                val shorts = ShortArray(clip.pcm16k.size) { i ->
                    (clip.pcm16k[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                }
                val track = AudioTrack.Builder()
                    .setAudioAttributes(
                        AudioAttributes.Builder()
                            .setUsage(AudioAttributes.USAGE_MEDIA)
                            .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                            .build()
                    )
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                            .setSampleRate(AudioDecoder.TARGET_SAMPLE_RATE)
                            .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(shorts.size * 2)
                    .setTransferMode(AudioTrack.MODE_STATIC)
                    .build()
                track.write(shorts, 0, shorts.size)
                track.play()
                Thread.sleep((clip.durationSec * 1000L).toLong() + 150L)
                track.release()
            } catch (e: Exception) {
                runOnUiThread { Toast.makeText(this, "Playback failed: ${e.message}", Toast.LENGTH_SHORT).show() }
            }
        }
    }

    private fun startLoopPlayback(frame: SpectrogramView.FrameScore) {
        stopLoopPlayback()
        val clip = currentClip ?: return
        val sr = AudioDecoder.TARGET_SAMPLE_RATE
        val pad = (sr * 0.20f).toInt()
        val start = (frame.startSample - pad).coerceIn(0, clip.pcm16k.lastIndex)
        val end = (frame.endSample + pad).coerceIn(start + 1, clip.pcm16k.size)
        val count = end - start
        val shorts = ShortArray(count) { i ->
            (clip.pcm16k[start + i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
        }

        try {
            val track = AudioTrack.Builder()
                .setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_MEDIA)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                        .setSampleRate(sr)
                        .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                        .build()
                )
                .setBufferSizeInBytes(shorts.size * 2)
                .setTransferMode(AudioTrack.MODE_STATIC)
                .build()
            track.write(shorts, 0, shorts.size)
            track.setLoopPoints(0, count, -1)
            track.play()
            loopTrack = track

            btnSingleStopLoop.visibility = View.VISIBLE
            btnSingleStopLoop.text = "🔁 Looping ${"%.1f".format(frame.startSec)}s – ${"%.1f".format(frame.endSec)}s  [Tap to Stop]"
        } catch (e: Exception) {
            Toast.makeText(this, "Loop playback failed: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun stopLoopPlayback() {
        try { loopTrack?.stop() } catch (_: Exception) {}
        try { loopTrack?.release() } catch (_: Exception) {}
        loopTrack = null
        if (::btnSingleStopLoop.isInitialized) {
            btnSingleStopLoop.visibility = View.GONE
        }
    }

    private fun analyzeCurrentClip() {
        stopLoopPlayback()
        val clip = currentClip ?: return
        btnSingleAnalyze.isEnabled = false
        lastExportedDossier = null
        layoutSinglePdfActions.visibility = View.GONE
        tvSingleStatus.text = "Running on-device ONNX analysis ($activeLanguage)..."
        worker.execute {
            var engine: OnnxInferenceEngine? = null
            try {
                val features = FeatureExtractor(AudioDecoder.TARGET_SAMPLE_RATE).extract(clip.pcm16k)
                engine = OnnxInferenceEngine(applicationContext)
                val res = engine.predict(features, activeLanguage)
                val frames = SpectrogramView.computeFrames(
                    clip.pcm16k,
                    AudioDecoder.TARGET_SAMPLE_RATE,
                    res.syntheticProbability
                )
                runOnUiThread {
                    renderResult(res.syntheticProbability, res.inferenceTimeMs, features, frames)
                    tvSingleStatus.text = clip.qualityMessage
                    btnSingleAnalyze.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    tvSingleStatus.text = "Analysis failed: ${e.message}"
                    btnSingleAnalyze.isEnabled = true
                }
            } finally {
                engine?.close()
            }
        }
    }

    private fun renderResult(
        prob: Float,
        inferMs: Double,
        f: FloatArray,
        frames: List<SpectrogramView.FrameScore>
    ) {
        cardSingleResult.visibility = View.VISIBLE
        spectrogramSingle.setFrames(frames)
        val pctFake = (prob * 100f).toInt().coerceIn(0, 100)
        val pctReal = 100 - pctFake

        val rationaleEn: String
        when {
            prob >= 0.65f -> {
                cardSingleResult.setBackgroundColor(Color.parseColor("#FEE2E2"))
                tvSingleVerdictEn.setTextColor(Color.parseColor("#B91C1C"))
                tvSingleVerdictMl.setTextColor(Color.parseColor("#991B1B"))
                tvSingleVerdictEn.text = "🔴 SYNTHETIC (AI VOICE)"
                tvSingleVerdictMl.text = "കൃത്രിമ AI ശബ്ദം കണ്ടെത്തി"
                tvSingleConfidence.text = "Synthetic Risk: $pctFake% • Inference: ${"%.1f".format(inferMs)} ms"
                rationaleEn = "Low natural micro-tremor and synthetic spectral smoothness detected."
                tvSingleRationaleEn.text = rationaleEn
                tvSingleRationaleMl.text = "സ്വാഭാവിക ശബ്ദ വ്യതിയാനങ്ങൾ കുറവാണ്; AI ശബ്ദത്തിന്റെ ലക്ഷണങ്ങളുണ്ട്."
            }
            prob <= 0.35f -> {
                cardSingleResult.setBackgroundColor(Color.parseColor("#DCFCE7"))
                tvSingleVerdictEn.setTextColor(Color.parseColor("#166534"))
                tvSingleVerdictMl.setTextColor(Color.parseColor("#14532D"))
                tvSingleVerdictEn.text = "🟢 REAL HUMAN VOICE"
                tvSingleVerdictMl.text = "യഥാർത്ഥ മനുഷ്യ ശബ്ദം"
                tvSingleConfidence.text = "Human Confidence: $pctReal% • Inference: ${"%.1f".format(inferMs)} ms"
                rationaleEn = "Healthy vocal jitter, shimmer, and natural pitch transitions detected."
                tvSingleRationaleEn.text = rationaleEn
                tvSingleRationaleMl.text = "സ്വാഭാവിക ശബ്ദ വ്യതിയാനങ്ങളും മനുഷ്യ ശബ്ദത്തിന്റെ ലക്ഷണങ്ങളും കണ്ടെത്തി."
            }
            else -> {
                cardSingleResult.setBackgroundColor(Color.parseColor("#FEF3C7"))
                tvSingleVerdictEn.setTextColor(Color.parseColor("#92400E"))
                tvSingleVerdictMl.setTextColor(Color.parseColor("#78350F"))
                tvSingleVerdictEn.text = "🟡 UNCERTAIN"
                tvSingleVerdictMl.text = "സംശയാസ്പദം — നേരിട്ട് ഉറപ്പാക്കുക"
                tvSingleConfidence.text = "Risk Score: $pctFake% • Inference: ${"%.1f".format(inferMs)} ms"
                rationaleEn = "Borderline result. Verify the speaker using a trusted phone call."
                tvSingleRationaleEn.text = rationaleEn
                tvSingleRationaleMl.text = "ഫലം വ്യക്തമല്ല. നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക."
            }
        }

        lastProb = prob
        lastInferMs = inferMs
        lastFeatures = f
        lastRationaleEn = rationaleEn

        tvSingleBiometrics.text = buildString {
            appendLine("Pitch (F0 mean): ${"%.1f".format(f[288])} Hz (${"%.0f".format(f[290])}–${"%.0f".format(f[291])} Hz)")
            appendLine("Jitter (local): ${"%.5f".format(f[280])}")
            appendLine("Shimmer (local): ${"%.5f".format(f[284])}")
            appendLine("HNR (mean): ${"%.2f".format(f[298])} dB")
            appendLine("delta_var (mean): ${"%.5f".format(f[296])}")
            append("Spectral Slope: ${"%.5f".format(f[312])}")
        }
    }

    private fun exportPdfDossier() {
        val clip = currentClip ?: return
        val prob = lastProb ?: return
        val features = lastFeatures ?: return

        btnSingleExportPdf.isEnabled = false
        btnSingleExportPdf.text = "Generating SHA-256 & Legal PDF..."
        worker.execute {
            try {
                val dossier = BsaReportExporter.generateSinglePdf(
                    context = applicationContext,
                    input = BsaReportExporter.SingleReportInput(
                        fileName = currentFileName,
                        audioUri = currentAudioUri,
                        pcm16k = clip.pcm16k,
                        durationSec = clip.durationSec,
                        language = activeLanguage,
                        syntheticProb = prob,
                        inferenceMs = lastInferMs,
                        features = features,
                        rationaleEn = lastRationaleEn
                    )
                )
                runOnUiThread {
                    lastExportedDossier = dossier
                    layoutSinglePdfActions.visibility = View.VISIBLE
                    btnSingleExportPdf.isEnabled = true
                    btnSingleExportPdf.text = "📄 Re-Export Legal Dossier (PDF)"
                    Toast.makeText(this, "Saved: ${dossier.file.name}", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    btnSingleExportPdf.isEnabled = true
                    btnSingleExportPdf.text = "📄 Export Legal Dossier (BSA / Sec. 65B PDF)"
                    Toast.makeText(this, "PDF export failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    override fun onPause() {
        stopLoopPlayback()
        super.onPause()
    }

    override fun onDestroy() {
        isRecording.set(false)
        stopLoopPlayback()
        worker.shutdownNow()
        super.onDestroy()
    }
}