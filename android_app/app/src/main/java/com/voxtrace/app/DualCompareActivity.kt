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
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TableLayout
import android.widget.TableRow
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

class DualCompareActivity : AppCompatActivity() {

    private val worker = Executors.newSingleThreadExecutor()
    private var blindMode = false
    private var clipA: DecodedAudioClip? = null
    private var clipB: DecodedAudioClip? = null
    private var uriA: Uri? = null
    private var uriB: Uri? = null
    private var nameA: String = "sample_a.wav"
    private var nameB: String = "sample_b.wav"
    private var loopTrack: AudioTrack? = null

    // Day 26: Cached comparison results for PDF export
    private var lastProbA: Float? = null
    private var lastProbB: Float? = null
    private var lastFeaturesA: FloatArray? = null
    private var lastFeaturesB: FloatArray? = null
    private var lastSummaryEn: String = ""
    private var lastExportedDossier: BsaReportExporter.ExportedDossier? = null

    private lateinit var btnModeLabeled: Button
    private lateinit var btnModeBlind: Button
    private lateinit var tvSampleALabel: TextView
    private lateinit var tvSampleBLabel: TextView
    private lateinit var tvStatusA: TextView
    private lateinit var tvStatusB: TextView
    private lateinit var btnCompareNow: Button
    private lateinit var layoutCompareResults: LinearLayout
    private lateinit var tvVerdictA: TextView
    private lateinit var tvVerdictB: TextView
    private lateinit var spectrogramA: SpectrogramView
    private lateinit var spectrogramB: SpectrogramView
    private lateinit var btnDualStopLoop: Button
    private lateinit var tableDeltaMetrics: TableLayout
    private lateinit var tvCompareSummary: TextView
    private lateinit var btnDualExportPdf: Button
    private lateinit var layoutDualPdfActions: LinearLayout
    private lateinit var btnDualOpenPdf: Button
    private lateinit var btnDualSharePdf: Button

    private val pickA = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) decodeClip(uri, true)
    }
    private val pickB = registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
        if (uri != null) decodeClip(uri, false)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_dual_compare)

        btnModeLabeled = findViewById(R.id.btnModeLabeled)
        btnModeBlind = findViewById(R.id.btnModeBlind)
        tvSampleALabel = findViewById(R.id.tvSampleALabel)
        tvSampleBLabel = findViewById(R.id.tvSampleBLabel)
        tvStatusA = findViewById(R.id.tvStatusA)
        tvStatusB = findViewById(R.id.tvStatusB)
        btnCompareNow = findViewById(R.id.btnCompareNow)
        layoutCompareResults = findViewById(R.id.layoutCompareResults)
        tvVerdictA = findViewById(R.id.tvVerdictA)
        tvVerdictB = findViewById(R.id.tvVerdictB)
        spectrogramA = findViewById(R.id.spectrogramA)
        spectrogramB = findViewById(R.id.spectrogramB)
        btnDualStopLoop = findViewById(R.id.btnDualStopLoop)
        tableDeltaMetrics = findViewById(R.id.tableDeltaMetrics)
        tvCompareSummary = findViewById(R.id.tvCompareSummary)
        btnDualExportPdf = findViewById(R.id.btnDualExportPdf)
        layoutDualPdfActions = findViewById(R.id.layoutDualPdfActions)
        btnDualOpenPdf = findViewById(R.id.btnDualOpenPdf)
        btnDualSharePdf = findViewById(R.id.btnDualSharePdf)

        btnModeLabeled.setOnClickListener { setMode(false) }
        btnModeBlind.setOnClickListener { setMode(true) }
        findViewById<Button>(R.id.btnPickA).setOnClickListener { pickA.launch("audio/*") }
        findViewById<Button>(R.id.btnPickB).setOnClickListener { pickB.launch("audio/*") }
        findViewById<Button>(R.id.btnRecA).setOnClickListener { recordThreeSeconds(true) }
        findViewById<Button>(R.id.btnRecB).setOnClickListener { recordThreeSeconds(false) }
        btnCompareNow.setOnClickListener { compareClips() }

        btnDualStopLoop.setOnClickListener {
            stopLoopPlayback()
            spectrogramA.clearSelection()
            spectrogramB.clearSelection()
        }
        spectrogramA.onSegmentTapped = { frame ->
            spectrogramB.clearSelection()
            if (frame == null) stopLoopPlayback() else startLoopPlayback(clipA, "Sample A", frame)
        }
        spectrogramB.onSegmentTapped = { frame ->
            spectrogramA.clearSelection()
            if (frame == null) stopLoopPlayback() else startLoopPlayback(clipB, "Sample B", frame)
        }

        // Day 26: PDF Export, Open, and Share listeners
        btnDualExportPdf.setOnClickListener { exportDualPdfDossier() }
        btnDualOpenPdf.setOnClickListener {
            lastExportedDossier?.let { BsaReportExporter.openPdf(this, it.file) }
        }
        btnDualSharePdf.setOnClickListener {
            lastExportedDossier?.let { BsaReportExporter.sharePdf(this, it.file, it.caseId) }
        }
    }

    private fun setMode(isBlind: Boolean) {
        blindMode = isBlind
        btnModeLabeled.setBackgroundColor(Color.parseColor(if (!isBlind) "#1E3A8A" else "#CBD5E1"))
        btnModeLabeled.setTextColor(if (!isBlind) Color.WHITE else Color.parseColor("#0F172A"))
        btnModeBlind.setBackgroundColor(Color.parseColor(if (isBlind) "#1E3A8A" else "#CBD5E1"))
        btnModeBlind.setTextColor(if (isBlind) Color.WHITE else Color.parseColor("#0F172A"))

        tvSampleALabel.text = if (isBlind) "Sample A (Unlabeled)" else "Sample A — Reference (Real)"
        tvSampleBLabel.text = if (isBlind) "Sample B (Unlabeled)" else "Sample B — Suspect Clip"
    }

    private fun decodeClip(uri: Uri, isA: Boolean) {
        stopLoopPlayback()
        val statusView = if (isA) tvStatusA else tvStatusB
        statusView.text = "Decoding..."
        lastExportedDossier = null
        layoutDualPdfActions.visibility = View.GONE
        worker.execute {
            try {
                val decoded = AudioDecoder.decodeUri(applicationContext, uri)
                val display = BsaReportExporter.resolveDisplayName(applicationContext, uri, if (isA) "sample_a.wav" else "sample_b.wav")
                if (isA) {
                    clipA = decoded; uriA = uri; nameA = display
                } else {
                    clipB = decoded; uriB = uri; nameB = display
                }
                runOnUiThread {
                    statusView.text = decoded.qualityMessage
                    btnCompareNow.isEnabled = (clipA != null && clipB != null)
                }
            } catch (e: Exception) {
                runOnUiThread { statusView.text = "Error: ${e.message}" }
            }
        }
    }

    @SuppressLint("MissingPermission")
    private fun recordThreeSeconds(isA: Boolean) {
        stopLoopPlayback()
        val statusView = if (isA) tvStatusA else tvStatusB
        statusView.text = "Recording 3s..."
        lastExportedDossier = null
        layoutDualPdfActions.visibility = View.GONE
        worker.execute {
            val sr = AudioDecoder.TARGET_SAMPLE_RATE
            val target = sr * 3
            val pcm = FloatArray(target)
            var written = 0
            val minBuf = AudioRecord.getMinBufferSize(sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT)
            var rec: AudioRecord? = null
            try {
                rec = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sr, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, maxOf(minBuf, sr)
                )
                rec.startRecording()
                val buf = ShortArray(1600)
                while (written < target) {
                    val n = rec.read(buf, 0, minOf(buf.size, target - written))
                    if (n > 0) {
                        for (i in 0 until n) pcm[written + i] = buf[i] / 32768.0f
                        written += n
                    }
                }
                val clip = AudioDecoder.fromPcmBuffer(pcm)
                val tsName = "mic_${if (isA) "A" else "B"}_${System.currentTimeMillis() / 1000}.wav"
                if (isA) {
                    clipA = clip; uriA = null; nameA = tsName
                } else {
                    clipB = clip; uriB = null; nameB = tsName
                }
                runOnUiThread {
                    statusView.text = clip.qualityMessage
                    btnCompareNow.isEnabled = (clipA != null && clipB != null)
                }
            } catch (e: Exception) {
                runOnUiThread { statusView.text = "Rec error: ${e.message}" }
            } finally {
                try { rec?.stop() } catch (_: Exception) {}
                try { rec?.release() } catch (_: Exception) {}
            }
        }
    }

    private fun startLoopPlayback(clip: DecodedAudioClip?, label: String, frame: SpectrogramView.FrameScore) {
        stopLoopPlayback()
        if (clip == null) return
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
            btnDualStopLoop.visibility = View.VISIBLE
            btnDualStopLoop.text = "🔁 Looping $label (${"%.1f".format(frame.startSec)}s–${"%.1f".format(frame.endSec)}s)  [Tap to Stop]"
        } catch (e: Exception) {
            Toast.makeText(this, "Loop failed: ${e.message}", Toast.LENGTH_SHORT).show()
        }
    }

    private fun stopLoopPlayback() {
        try { loopTrack?.stop() } catch (_: Exception) {}
        try { loopTrack?.release() } catch (_: Exception) {}
        loopTrack = null
        if (::btnDualStopLoop.isInitialized) {
            btnDualStopLoop.visibility = View.GONE
        }
    }

    private fun compareClips() {
        stopLoopPlayback()
        val a = clipA ?: return
        val b = clipB ?: return
        btnCompareNow.isEnabled = false
        lastExportedDossier = null
        layoutDualPdfActions.visibility = View.GONE

        worker.execute {
            var engine: OnnxInferenceEngine? = null
            try {
                val extractor = FeatureExtractor(AudioDecoder.TARGET_SAMPLE_RATE)
                val fA = extractor.extract(a.pcm16k)
                val fB = extractor.extract(b.pcm16k)
                engine = OnnxInferenceEngine(applicationContext)
                val lang = ForensicMonitorService.activeLanguage
                val rA = engine.predict(fA, lang)
                val rB = engine.predict(fB, lang)

                val framesA = SpectrogramView.computeFrames(a.pcm16k, AudioDecoder.TARGET_SAMPLE_RATE, rA.syntheticProbability)
                val framesB = SpectrogramView.computeFrames(b.pcm16k, AudioDecoder.TARGET_SAMPLE_RATE, rB.syntheticProbability)

                runOnUiThread {
                    renderComparison(rA.syntheticProbability, rB.syntheticProbability, fA, fB, framesA, framesB)
                    btnCompareNow.isEnabled = true
                }
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Compare failed: ${e.message}", Toast.LENGTH_LONG).show()
                    btnCompareNow.isEnabled = true
                }
            } finally {
                engine?.close()
            }
        }
    }

    private fun renderComparison(
        probA: Float,
        probB: Float,
        fA: FloatArray,
        fB: FloatArray,
        framesA: List<SpectrogramView.FrameScore>,
        framesB: List<SpectrogramView.FrameScore>
    ) {
        layoutCompareResults.visibility = View.VISIBLE
        styleVerdictCard(tvVerdictA, if (blindMode) "Sample A" else "Reference (A)", probA)
        styleVerdictCard(tvVerdictB, if (blindMode) "Sample B" else "Suspect (B)", probB)
        spectrogramA.setFrames(framesA)
        spectrogramB.setFrames(framesB)

        tableDeltaMetrics.removeAllViews()
        addTableRow("Metric", "A", "B", "Δ (B-A)", true)
        val rows = listOf(
            Pair("delta_var", 296),
            Pair("Pitch F0", 288),
            Pair("Jitter", 280),
            Pair("Shimmer", 284),
            Pair("HNR (dB)", 298)
        )
        for ((label, idx) in rows) {
            val vA = fA[idx]
            val vB = fB[idx]
            val delta = vB - vA
            addTableRow(label, "%.4f".format(vA), "%.4f".format(vB), "%+.4f".format(delta), false)
        }

        val summaryEn = when {
            probA <= 0.35f && probB >= 0.65f -> "Sample A appears human while Sample B shows strong AI clone artifacts."
            probB <= 0.35f && probA >= 0.65f -> "Sample B appears human while Sample A shows strong AI clone artifacts."
            probA >= 0.65f && probB >= 0.65f -> "Both samples show synthetic AI voice characteristics."
            probA <= 0.35f && probB <= 0.35f -> "Both samples appear consistent with natural human speech."
            else -> "At least one sample is borderline/uncertain. Verify directly."
        }
        val summaryMl = when {
            probA <= 0.35f && probB >= 0.65f -> "സാമ്പിൾ A സ്വാഭാവികമാണ്; സാമ്പിൾ B കൃത്രിമ AI ശബ്ദത്തിന്റെ ലക്ഷണങ്ങൾ കാണിക്കുന്നു."
            probB <= 0.35f && probA >= 0.65f -> "സാമ്പിൾ B സ്വാഭാവികമാണ്; സാമ്പിൾ A കൃത്രിമ AI ശബ്ദത്തിന്റെ ലക്ഷണങ്ങൾ കാണിക്കുന്നു."
            probA >= 0.65f && probB >= 0.65f -> "രണ്ട് സാമ്പിളുകളിലും കൃത്രിമ ശബ്ദ ലക്ഷണങ്ങൾ കാണുന്നു."
            probA <= 0.35f && probB <= 0.35f -> "രണ്ട് സാമ്പിളുകളും സ്വാഭാവിക മനുഷ്യ ശബ്ദമായി കാണപ്പെടുന്നു."
            else -> "ഫലം വ്യക്തമല്ല. നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക."
        }
        tvCompareSummary.text = "$summaryEn\n$summaryMl"

        lastProbA = probA
        lastProbB = probB
        lastFeaturesA = fA
        lastFeaturesB = fB
        lastSummaryEn = summaryEn
    }

    private fun exportDualPdfDossier() {
        val a = clipA ?: return
        val b = clipB ?: return
        val pA = lastProbA ?: return
        val pB = lastProbB ?: return
        val fA = lastFeaturesA ?: return
        val fB = lastFeaturesB ?: return

        btnDualExportPdf.isEnabled = false
        btnDualExportPdf.text = "Generating Hashes & Dual Legal PDF..."
        worker.execute {
            try {
                val dossier = BsaReportExporter.generateDualPdf(
                    context = applicationContext,
                    input = BsaReportExporter.DualReportInput(
                        modeLabel = if (blindMode) "Mode 2: Blind Auto" else "Mode 1: Labeled",
                        fileA = nameA,
                        uriA = uriA,
                        pcmA = a.pcm16k,
                        durationA = a.durationSec,
                        probA = pA,
                        featuresA = fA,
                        fileB = nameB,
                        uriB = uriB,
                        pcmB = b.pcm16k,
                        durationB = b.durationSec,
                        probB = pB,
                        featuresB = fB,
                        summaryEn = lastSummaryEn
                    )
                )
                runOnUiThread {
                    lastExportedDossier = dossier
                    layoutDualPdfActions.visibility = View.VISIBLE
                    btnDualExportPdf.isEnabled = true
                    btnDualExportPdf.text = "📄 Re-Export Dual Legal Dossier (PDF)"
                    Toast.makeText(this, "Saved: ${dossier.file.name}", Toast.LENGTH_LONG).show()
                }
            } catch (e: Exception) {
                runOnUiThread {
                    btnDualExportPdf.isEnabled = true
                    btnDualExportPdf.text = "📄 Export Dual Legal Dossier (BSA / Sec. 65B PDF)"
                    Toast.makeText(this, "PDF export failed: ${e.message}", Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun styleVerdictCard(tv: TextView, label: String, prob: Float) {
        val pctFake = (prob * 100f).toInt().coerceIn(0, 100)
        val pctReal = 100 - pctFake
        when {
            prob >= 0.65f -> {
                tv.setBackgroundColor(Color.parseColor("#FEE2E2"))
                tv.setTextColor(Color.parseColor("#991B1B"))
                tv.text = "$label\n🔴 SYNTHETIC\n$pctFake% risk"
            }
            prob <= 0.35f -> {
                tv.setBackgroundColor(Color.parseColor("#DCFCE7"))
                tv.setTextColor(Color.parseColor("#166534"))
                tv.text = "$label\n🟢 REAL\n$pctReal% real"
            }
            else -> {
                tv.setBackgroundColor(Color.parseColor("#FEF3C7"))
                tv.setTextColor(Color.parseColor("#92400E"))
                tv.text = "$label\n🟡 UNCERTAIN\n$pctFake% risk"
            }
        }
    }

    private fun addTableRow(c1: String, c2: String, c3: String, c4: String, isHeader: Boolean) {
        val row = TableRow(this)
        val cells = listOf(c1, c2, c3, c4)
        for (txt in cells) {
            val tv = TextView(this).apply {
                text = txt
                setPadding(6, 10, 6, 10)
                textSize = if (isHeader) 12f else 11.5f
                setTextColor(if (isHeader) Color.parseColor("#1E3A8A") else Color.parseColor("#0F172A"))
                gravity = Gravity.CENTER
            }
            row.addView(tv)
        }
        tableDeltaMetrics.addView(row)
    }

    override fun onPause() {
        stopLoopPlayback()
        super.onPause()
    }

    override fun onDestroy() {
        stopLoopPlayback()
        worker.shutdownNow()
        super.onDestroy()
    }
}