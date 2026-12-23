package com.voxtrace.app

import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.voxtrace.app.audio.AudioDecoderHelper
import com.voxtrace.app.audio.FeatureExtractor
import com.voxtrace.app.ml.OnnxInferenceEngine
import java.util.concurrent.Executors
import kotlin.math.max

// Day 23: Receives shared WhatsApp / Telegram voice notes (.opus / .ogg / audio files)
// directly from the Android Share Sheet. In Auto mode, runs both English and Malayalam
// ONNX models and displays the verdict from the model with the highest confidence score.
class ShareReceiverActivity : AppCompatActivity() {

    private enum class ModelMode { AUTO, ENGLISH, MALAYALAM }

    private val worker = Executors.newSingleThreadExecutor()

    private var currentMode = ModelMode.AUTO
    private var cachedEnglishProb: Float? = null
    private var cachedMalayalamProb: Float? = null
    private var cachedDurationSec: Float = 0f
    private var cachedLaunderingWarning: Boolean = false
    private var cachedLaunderingReason: String = ""

    private lateinit var layoutLoading: LinearLayout
    private lateinit var layoutResult: LinearLayout
    private lateinit var layoutError: LinearLayout
    private lateinit var bannerVerdict: LinearLayout

    private lateinit var btnLangAuto: Button
    private lateinit var btnLangEn: Button
    private lateinit var btnLangMl: Button

    private lateinit var tvVerdictBadgeEn: TextView
    private lateinit var tvVerdictBadgeMl: TextView
    private lateinit var tvConfidenceScore: TextView
    private lateinit var tvModelBreakdown: TextView
    private lateinit var tvLaunderingAlert: TextView
    private lateinit var tvSummaryEn: TextView
    private lateinit var tvSummaryMl: TextView
    private lateinit var tvErrorMessage: TextView

    private lateinit var btnDone: Button
    private lateinit var btnOpenReport: Button
    private lateinit var btnErrorClose: Button

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.dialog_share_verdict)
        setFinishOnTouchOutside(true)

        bindViews()
        setupListeners()
        handleShareIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        currentMode = ModelMode.AUTO
        cachedEnglishProb = null
        cachedMalayalamProb = null
        showLoading()
        handleShareIntent(intent)
    }

    private fun bindViews() {
        layoutLoading = findViewById(R.id.layoutLoading)
        layoutResult = findViewById(R.id.layoutResult)
        layoutError = findViewById(R.id.layoutError)
        bannerVerdict = findViewById(R.id.bannerVerdict)

        btnLangAuto = findViewById(R.id.btnLangAuto)
        btnLangEn = findViewById(R.id.btnLangEn)
        btnLangMl = findViewById(R.id.btnLangMl)

        tvVerdictBadgeEn = findViewById(R.id.tvVerdictBadgeEn)
        tvVerdictBadgeMl = findViewById(R.id.tvVerdictBadgeMl)
        tvConfidenceScore = findViewById(R.id.tvConfidenceScore)
        tvModelBreakdown = findViewById(R.id.tvModelBreakdown)
        tvLaunderingAlert = findViewById(R.id.tvLaunderingAlert)
        tvSummaryEn = findViewById(R.id.tvSummaryEn)
        tvSummaryMl = findViewById(R.id.tvSummaryMl)
        tvErrorMessage = findViewById(R.id.tvErrorMessage)

        btnDone = findViewById(R.id.btnDone)
        btnOpenReport = findViewById(R.id.btnOpenReport)
        btnErrorClose = findViewById(R.id.btnErrorClose)
    }

    private fun setupListeners() {
        btnDone.setOnClickListener { finish() }
        btnErrorClose.setOnClickListener { finish() }
        btnOpenReport.setOnClickListener {
            startActivity(Intent(this, MainActivity::class.java))
            finish()
        }

        btnLangAuto.setOnClickListener {
            currentMode = ModelMode.AUTO
            renderForCurrentMode()
        }
        btnLangEn.setOnClickListener {
            currentMode = ModelMode.ENGLISH
            renderForCurrentMode()
        }
        btnLangMl.setOnClickListener {
            currentMode = ModelMode.MALAYALAM
            renderForCurrentMode()
        }
    }

    private fun handleShareIntent(incomingIntent: Intent?) {
        val audioUri = extractSharedUri(incomingIntent)
        if (audioUri == null) {
            showError("No voice note file was received. Please try sharing again.")
            return
        }
        analyzeSharedAudio(audioUri)
    }

    private fun extractSharedUri(intent: Intent?): Uri? {
        if (intent?.action != Intent.ACTION_SEND) return null

        val extraUri = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent.getParcelableExtra(Intent.EXTRA_STREAM)
        }
        if (extraUri != null) return extraUri

        val clipData = intent.clipData
        if (clipData != null && clipData.itemCount > 0) {
            return clipData.getItemAt(0).uri
        }
        return null
    }

    private fun analyzeSharedAudio(uri: Uri) {
        if (worker.isShutdown) return

        worker.execute {
            var engine: OnnxInferenceEngine? = null
            try {
                // 1. Decode .opus/.ogg/audio URI to 16 kHz mono PCM in memory (max 30s)
                val decoded = AudioDecoderHelper.decodeUriTo16kMono(applicationContext, uri)

                // 2. Extract 314 acoustic features once
                val extractor = FeatureExtractor(AudioDecoderHelper.TARGET_SAMPLE_RATE)
                val features = extractor.extract(decoded.pcm16k)

                // 3. Score with BOTH English and Malayalam ONNX models on the same features
                engine = OnnxInferenceEngine(applicationContext)
                val enResult = engine.predict(features, "english")
                val mlResult = engine.predict(features, "malayalam")

                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        cachedEnglishProb = enResult.syntheticProbability
                        cachedMalayalamProb = mlResult.syntheticProbability
                        cachedDurationSec = decoded.durationSec
                        cachedLaunderingWarning = decoded.launderingWarning
                        cachedLaunderingReason = decoded.launderingReason
                        renderForCurrentMode()
                    }
                }
            } catch (e: Exception) {
                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        showError("Could not scan voice note: ${e.message ?: "Unsupported format"}")
                    }
                }
            } finally {
                engine?.close()
            }
        }
    }

    private fun renderForCurrentMode() {
        val enProb = cachedEnglishProb ?: return
        val mlProb = cachedMalayalamProb ?: return

        updateToggleStyles()

        val enConf = confidenceOf(enProb)
        val mlConf = confidenceOf(mlProb)

        val (selectedProb, modelLabel) = when (currentMode) {
            ModelMode.ENGLISH -> Pair(enProb, "English Model")
            ModelMode.MALAYALAM -> Pair(mlProb, "Malayalam Model")
            ModelMode.AUTO -> {
                if (mlConf > enConf) {
                    Pair(mlProb, "Auto → Malayalam (highest confidence)")
                } else {
                    Pair(enProb, "Auto → English (highest confidence)")
                }
            }
        }

        val modelsDisagree = isSyntheticLean(enProb) != isSyntheticLean(mlProb)
        renderVerdict(
            syntheticProb = selectedProb,
            modelLabel = modelLabel,
            enProb = enProb,
            mlProb = mlProb,
            showDisagreementNote = (currentMode == ModelMode.AUTO && modelsDisagree)
        )
    }

    private fun renderVerdict(
        syntheticProb: Float,
        modelLabel: String,
        enProb: Float,
        mlProb: Float,
        showDisagreementNote: Boolean
    ) {
        layoutLoading.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutResult.visibility = View.VISIBLE

        val percentFake = (syntheticProb * 100f).toInt().coerceIn(0, 100)
        val percentReal = 100 - percentFake

        // Dynamic 3-Zone Triage (<= 0.35 Real, >= 0.55 Synthetic)
        when {
            syntheticProb >= 0.55f -> {
                bannerVerdict.setBackgroundColor(Color.parseColor("#FEE2E2"))
                tvVerdictBadgeEn.setTextColor(Color.parseColor("#B91C1C"))
                tvVerdictBadgeMl.setTextColor(Color.parseColor("#991B1B"))
                tvVerdictBadgeEn.text = "🔴 AI VOICE CLONE (SYNTHETIC)"
                tvVerdictBadgeMl.text = "🚨 AI ശബ്ദ തട്ടിപ്പ് സാധ്യത! പണം അയക്കരുത്"
                tvConfidenceScore.text = "Synthetic Risk: $percentFake% • ${"%.1f".format(cachedDurationSec)}s"
                tvSummaryEn.text = "Strong signs of synthetic voice generation detected. Do not send money or share OTPs."
                tvSummaryMl.text = "കൃത്രിമ ശബ്ദത്തിന്റെ ലക്ഷണങ്ങൾ കണ്ടെത്തി. പണമോ OTP-യോ പങ്കുവെക്കരുത്."
            }
            syntheticProb <= 0.35f -> {
                bannerVerdict.setBackgroundColor(Color.parseColor("#DCFCE7"))
                tvVerdictBadgeEn.setTextColor(Color.parseColor("#166534"))
                tvVerdictBadgeMl.setTextColor(Color.parseColor("#14532D"))
                tvVerdictBadgeEn.text = "🟢 REAL HUMAN VOICE"
                tvVerdictBadgeMl.text = "യഥാർത്ഥ മനുഷ്യ ശബ്ദം"
                tvConfidenceScore.text = "Human Confidence: $percentReal% • ${"%.1f".format(cachedDurationSec)}s"
                tvSummaryEn.text = "Natural vocal variations and micro-tremors detected. No strong AI artifacts found."
                tvSummaryMl.text = "സ്വാഭാവിക ശബ്ദ വ്യതിയാനങ്ങൾ കണ്ടെത്തി. വ്യാജ ശബ്ദ ലക്ഷണങ്ങൾ കുറവാണ്."
            }
            else -> {
                bannerVerdict.setBackgroundColor(Color.parseColor("#FEF3C7"))
                tvVerdictBadgeEn.setTextColor(Color.parseColor("#92400E"))
                tvVerdictBadgeMl.setTextColor(Color.parseColor("#78350F"))
                tvVerdictBadgeEn.text = "🟡 UNCERTAIN / SUSPICIOUS"
                tvVerdictBadgeMl.text = "സംശയാസ്പദം — നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക"
                tvConfidenceScore.text = "Risk Score: $percentFake% • ${"%.1f".format(cachedDurationSec)}s"
                tvSummaryEn.text = "Results are borderline. Verify the sender by calling them directly on a trusted number."
                tvSummaryMl.text = "ഫലം വ്യക്തമല്ല. പണം അയക്കുന്നതിന് മുമ്പ് നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക."
            }
        }

        val enSummary = shortScoreLabel(enProb)
        val mlSummary = shortScoreLabel(mlProb)
        tvModelBreakdown.text = "$modelLabel\nEN: $enSummary  |  ML: $mlSummary"

        val warnings = mutableListOf<String>()
        if (cachedLaunderingWarning && cachedLaunderingReason.isNotEmpty()) {
            warnings.add(cachedLaunderingReason)
        }
        if (showDisagreementNote) {
            warnings.add("EN and ML models disagreed — showing the higher-confidence result. Tap English or മലയാളം above if you know the language.")
        }

        if (warnings.isNotEmpty()) {
            tvLaunderingAlert.visibility = View.VISIBLE
            tvLaunderingAlert.text = warnings.joinToString("\n") { "⚠️ $it" }
        } else {
            tvLaunderingAlert.visibility = View.GONE
        }
    }

    private fun updateToggleStyles() {
        val activeBg = ColorStateList.valueOf(Color.parseColor("#1E3A8A"))
        val inactiveBg = ColorStateList.valueOf(Color.parseColor("#E2E8F0"))
        val activeText = Color.WHITE
        val inactiveText = Color.parseColor("#0F172A")

        btnLangAuto.backgroundTintList = if (currentMode == ModelMode.AUTO) activeBg else inactiveBg
        btnLangAuto.setTextColor(if (currentMode == ModelMode.AUTO) activeText else inactiveText)

        btnLangEn.backgroundTintList = if (currentMode == ModelMode.ENGLISH) activeBg else inactiveBg
        btnLangEn.setTextColor(if (currentMode == ModelMode.ENGLISH) activeText else inactiveText)

        btnLangMl.backgroundTintList = if (currentMode == ModelMode.MALAYALAM) activeBg else inactiveBg
        btnLangMl.setTextColor(if (currentMode == ModelMode.MALAYALAM) activeText else inactiveText)
    }

    private fun confidenceOf(syntheticProb: Float): Float = max(syntheticProb, 1f - syntheticProb)

    private fun isSyntheticLean(syntheticProb: Float): Boolean = syntheticProb >= 0.50f

    private fun shortScoreLabel(syntheticProb: Float): String {
        val pctFake = (syntheticProb * 100f).toInt().coerceIn(0, 100)
        val pctReal = 100 - pctFake
        return if (syntheticProb >= 0.50f) "$pctFake% Synthetic" else "$pctReal% Real"
    }

    private fun showLoading() {
        layoutResult.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutLoading.visibility = View.VISIBLE
    }

    private fun showError(message: String) {
        layoutLoading.visibility = View.GONE
        layoutResult.visibility = View.GONE
        layoutError.visibility = View.VISIBLE
        tvErrorMessage.text = message
    }

    override fun onDestroy() {
        worker.shutdownNow()
        super.onDestroy()
    }
}