package com.voxtrace.app

import android.app.AlertDialog
import android.content.Intent
import android.content.res.ColorStateList
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.voxtrace.app.audio.AudioDecoderHelper
import com.voxtrace.app.audio.FeatureExtractor
import com.voxtrace.app.audio.MetadataProvenanceScanner
import com.voxtrace.app.audio.MetadataScanResult
import com.voxtrace.app.ml.OnnxInferenceEngine
import com.voxtrace.app.ml.ScamIntentDetector
import com.voxtrace.app.ml.ScamIntentResult
import com.voxtrace.app.vault.FamilyVaultManager
import com.voxtrace.app.vault.VaultVerificationResult
import java.util.concurrent.Executors
import kotlin.math.max

// Day 23 + Day 24: Receives shared WhatsApp / Telegram voice notes (.opus / .ogg / audio files)
// directly from the Android Share Sheet. Combines 4 offline defense layers:
//   1. Dual-model ONNX acoustic scoring (English + Malayalam)
//   2. Encrypted Family Voice Vault (relative Δ divergence for enrolled relatives)
//   3. Offline Metadata & Provenance Header Scanner (C2PA / SynthID / AI tags)
//   4. Offline Scam-Intent Keyword Escalation (ported from intent_detector.py)
class ShareReceiverActivity : AppCompatActivity() {

    private enum class ModelMode { AUTO, ENGLISH, MALAYALAM }

    private val worker = Executors.newSingleThreadExecutor()

    private var currentMode = ModelMode.AUTO
    private var cachedEnglishProb: Float? = null
    private var cachedMalayalamProb: Float? = null
    private var cachedVaultResult: VaultVerificationResult? = null
    private var cachedMetadataResult: MetadataScanResult? = null
    private var cachedIntentResult: ScamIntentResult? = null
    private var cachedSharedText: String = ""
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
        cachedVaultResult = null
        cachedMetadataResult = null
        cachedIntentResult = null
        cachedSharedText = ""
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

        // Repurpose secondary button as an instant offline Scam-Intent Transcript Checker
        // (keeps full access to MainActivity if user taps again or uses app launcher).
        btnOpenReport.text = "Check Scam Words"
        btnOpenReport.setOnClickListener { showIntentCheckDialog() }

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

    private fun showIntentCheckDialog() {
        val input = EditText(this).apply {
            hint = "Type or paste what the caller said (e.g., Digital arrest, OTP, CBI, paisa ayakku)..."
            setText(cachedSharedText)
            setPadding(40, 28, 40, 28)
        }
        AlertDialog.Builder(this)
            .setTitle("Offline Scam-Intent Check")
            .setMessage("Scans English & transliterated Malayalam extortion keywords locally:")
            .setView(input)
            .setPositiveButton("Scan Words") { _, _ ->
                cachedSharedText = input.text?.toString().orEmpty()
                val enProb = cachedEnglishProb ?: 0f
                val mlProb = cachedMalayalamProb ?: 0f
                val bestProb = if (confidenceOf(mlProb) > confidenceOf(enProb)) mlProb else enProb
                cachedIntentResult = ScamIntentDetector.fuseScores(bestProb, cachedSharedText)
                renderForCurrentMode()
            }
            .setNeutralButton("Open App") { _, _ ->
                startActivity(Intent(this, MainActivity::class.java))
                finish()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun handleShareIntent(incomingIntent: Intent?) {
        val audioUri = extractSharedUri(incomingIntent)
        if (audioUri == null) {
            showError("No voice note file was received. Please try sharing again.")
            return
        }
        cachedSharedText = incomingIntent?.getStringExtra(Intent.EXTRA_TEXT).orEmpty()
        analyzeSharedAudio(audioUri, cachedSharedText)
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

    private fun analyzeSharedAudio(uri: Uri, sharedText: String) {
        if (worker.isShutdown) return

        worker.execute {
            var engine: OnnxInferenceEngine? = null
            try {
                // 1. Offline metadata / provenance header scan (C2PA, SynthID, AI generator tags)
                val metaResult = MetadataProvenanceScanner.scan(applicationContext, uri)

                // 2. Decode .opus/.ogg/audio URI to 16 kHz mono PCM in memory (max 30s)
                val decoded = AudioDecoderHelper.decodeUriTo16kMono(applicationContext, uri)

                // 3. Extract 314 acoustic features once
                val extractor = FeatureExtractor(AudioDecoderHelper.TARGET_SAMPLE_RATE)
                val features = extractor.extract(decoded.pcm16k)

                // 4. Score with BOTH English and Malayalam ONNX models on the same features
                engine = OnnxInferenceEngine(applicationContext)
                val enResult = engine.predict(features, "english")
                val mlResult = engine.predict(features, "malayalam")

                val enProb = enResult.syntheticProbability
                val mlProb = mlResult.syntheticProbability
                val bestProb = if (confidenceOf(mlProb) > confidenceOf(enProb)) mlProb else enProb

                // 5. Cross-check encrypted Family Voice Vault (relative Δ divergence)
                val vaultResult = FamilyVaultManager(applicationContext)
                    .verifyAgainstVault(features, bestProb)

                // 6. Offline scam-intent check on any shared text (if present)
                val intentResult = if (sharedText.isNotBlank()) {
                    ScamIntentDetector.fuseScores(bestProb, sharedText)
                } else {
                    null
                }

                runOnUiThread {
                    if (!isFinishing && !isDestroyed) {
                        cachedEnglishProb = enProb
                        cachedMalayalamProb = mlProb
                        cachedVaultResult = vaultResult
                        cachedMetadataResult = metaResult
                        cachedIntentResult = intentResult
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
        val vaultRes = cachedVaultResult
        val metaRes = cachedMetadataResult
        val intentRes = cachedIntentResult

        updateToggleStyles()

        // Priority 1 (Auto): AI provenance tag embedded in file header/name (catches unknown voices!)
        if (currentMode == ModelMode.AUTO && metaRes != null && metaRes.hasAiProvenanceTag) {
            renderMetadataAlert(metaRes, enProb, mlProb, intentRes)
            return
        }

        // Priority 2 (Auto): Family Voice Vault Δ-divergence clone warning
        if (currentMode == ModelMode.AUTO && vaultRes != null &&
            vaultRes.isIdentityMatch && vaultRes.isLikelyClone
        ) {
            renderVaultCloneAlert(vaultRes, enProb, mlProb, metaRes, intentRes)
            return
        }

        // Priority 3 (Auto): Scam-intent keyword escalation (catches unknown voices using scam scripts!)
        if (currentMode == ModelMode.AUTO && intentRes != null && intentRes.escalatedToThreat) {
            renderIntentThreatAlert(intentRes, enProb, mlProb, metaRes, vaultRes)
            return
        }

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
            vaultRes = vaultRes,
            metaRes = metaRes,
            intentRes = intentRes,
            showDisagreementNote = (currentMode == ModelMode.AUTO && modelsDisagree)
        )
    }

    private fun renderMetadataAlert(
        metaRes: MetadataScanResult,
        enProb: Float,
        mlProb: Float,
        intentRes: ScamIntentResult?
    ) {
        layoutLoading.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutResult.visibility = View.VISIBLE

        bannerVerdict.setBackgroundColor(Color.parseColor("#FEE2E2"))
        tvVerdictBadgeEn.setTextColor(Color.parseColor("#B91C1C"))
        tvVerdictBadgeMl.setTextColor(Color.parseColor("#991B1B"))
        tvVerdictBadgeEn.text = "🔴 AI-GENERATED AUDIO TAG DETECTED"
        tvVerdictBadgeMl.text = "🚨 AI ശബ്ദ ഫയൽ അടയാളം കണ്ടെത്തി!"
        tvConfidenceScore.text = "Provenance Tag: ${metaRes.matchedTags.joinToString(", ")} • ${"%.1f".format(cachedDurationSec)}s"
        tvSummaryEn.text = metaRes.summary + " Do not trust urgent money or OTP requests."
        tvSummaryMl.text = "ഫയൽ ഹെഡറിൽ AI നിർമ്മാണ അടയാളം കണ്ടെത്തി. പണമോ OTP-യോ പങ്കുവെക്കരുത്."
        tvModelBreakdown.text =
            "Auto → Offline Provenance Override\n" +
                    "Single-clip raw scores — EN: ${shortScoreLabel(enProb)}  |  ML: ${shortScoreLabel(mlProb)}"

        applyWarnings(metaRes, intentRes, showDisagreementNote = false)
    }

    private fun renderVaultCloneAlert(
        vaultRes: VaultVerificationResult,
        enProb: Float,
        mlProb: Float,
        metaRes: MetadataScanResult?,
        intentRes: ScamIntentResult?
    ) {
        layoutLoading.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutResult.visibility = View.VISIBLE

        val matchPct = (vaultRes.identitySimilarity.coerceIn(0f, 1f) * 100f).toInt()
        val divPct = vaultRes.acousticDivergencePct.toInt()

        bannerVerdict.setBackgroundColor(Color.parseColor("#FEE2E2"))
        tvVerdictBadgeEn.setTextColor(Color.parseColor("#B91C1C"))
        tvVerdictBadgeMl.setTextColor(Color.parseColor("#991B1B"))
        tvVerdictBadgeEn.text = "🔴 ${vaultRes.headlineEn}"
        tvVerdictBadgeMl.text = "🚨 ${vaultRes.headlineMl}"
        tvConfidenceScore.text = "Vault Match: $matchPct% • Δ Divergence: $divPct% • ${"%.1f".format(cachedDurationSec)}s"
        tvSummaryEn.text = vaultRes.detailEn
        tvSummaryMl.text = vaultRes.detailMl
        tvModelBreakdown.text =
            "Auto → Family Vault Override (Δ divergence caught clone)\n" +
                    "Single-clip raw scores — EN: ${shortScoreLabel(enProb)}  |  ML: ${shortScoreLabel(mlProb)}"

        applyWarnings(metaRes, intentRes, showDisagreementNote = false)
    }

    private fun renderIntentThreatAlert(
        intentRes: ScamIntentResult,
        enProb: Float,
        mlProb: Float,
        metaRes: MetadataScanResult?,
        vaultRes: VaultVerificationResult?
    ) {
        layoutLoading.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutResult.visibility = View.VISIBLE

        bannerVerdict.setBackgroundColor(Color.parseColor("#FEF3C7"))
        tvVerdictBadgeEn.setTextColor(Color.parseColor("#92400E"))
        tvVerdictBadgeMl.setTextColor(Color.parseColor("#78350F"))
        tvVerdictBadgeEn.text = "🚨 SUSPICIOUS_THREAT (SCAM SCRIPT)"
        tvVerdictBadgeMl.text = "⚠️ തട്ടിപ്പ് സൂചനയുള്ള സംഭാഷണം!"
        tvConfidenceScore.text =
            "Composite Risk: ${(intentRes.riskFinal * 100).toInt()}% (0.7×${"%.2f".format(intentRes.pSynth)} + 0.3×${"%.2f".format(intentRes.pIntent)}) • ${"%.1f".format(cachedDurationSec)}s"
        tvSummaryEn.text = intentRes.warningEn
        tvSummaryMl.text = intentRes.warningMl

        val vaultNote = if (vaultRes?.isIdentityMatch == true) {
            "Vault: Matched ${vaultRes.matchedProfile?.relationship}"
        } else {
            "Vault: Unknown voice"
        }
        tvModelBreakdown.text =
            "Auto → Scam-Intent Escalation\n" +
                    "EN: ${shortScoreLabel(enProb)}  |  ML: ${shortScoreLabel(mlProb)}\n$vaultNote"

        applyWarnings(metaRes, intentRes, showDisagreementNote = false)
    }

    private fun renderVerdict(
        syntheticProb: Float,
        modelLabel: String,
        enProb: Float,
        mlProb: Float,
        vaultRes: VaultVerificationResult?,
        metaRes: MetadataScanResult?,
        intentRes: ScamIntentResult?,
        showDisagreementNote: Boolean
    ) {
        layoutLoading.visibility = View.GONE
        layoutError.visibility = View.GONE
        layoutResult.visibility = View.VISIBLE

        val percentFake = (syntheticProb * 100f).toInt().coerceIn(0, 100)
        val percentReal = 100 - percentFake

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
                tvSummaryEn.text = "Natural vocal features detected. Tip: tap 'Check Scam Words' below if money or OTP is mentioned."
                tvSummaryMl.text = "സ്വാഭാവിക ശബ്ദ ലക്ഷണങ്ങൾ കണ്ടെത്തി. പണമോ OTP-യോ ആവശ്യപ്പെട്ടാൽ നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക."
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

        val vaultNote = when {
            vaultRes == null || vaultRes.matchedProfile == null -> "Vault: No trusted profiles enrolled"
            vaultRes.isIdentityMatch -> "Vault: Matched ${vaultRes.matchedProfile.relationship} (Δ ${vaultRes.acousticDivergencePct.toInt()}%)"
            else -> "Vault: Unknown voice (no match)"
        }
        val intentNote = if (intentRes != null && intentRes.matchedKeywords.isNotEmpty()) {
            "\nKeywords: ${intentRes.matchedKeywords.joinToString(", ")}"
        } else {
            ""
        }
        tvModelBreakdown.text =
            "$modelLabel\nEN: ${shortScoreLabel(enProb)}  |  ML: ${shortScoreLabel(mlProb)}\n$vaultNote$intentNote"

        applyWarnings(metaRes, intentRes, showDisagreementNote)
    }

    private fun applyWarnings(
        metaRes: MetadataScanResult?,
        intentRes: ScamIntentResult?,
        showDisagreementNote: Boolean
    ) {
        val warnings = mutableListOf<String>()
        if (cachedLaunderingWarning && cachedLaunderingReason.isNotEmpty()) {
            warnings.add(cachedLaunderingReason)
        }
        if (metaRes != null && metaRes.isSuspiciousEncoding && !metaRes.hasAiProvenanceTag) {
            warnings.add(metaRes.summary)
        }
        if (intentRes != null && intentRes.matchedKeywords.isNotEmpty() && !intentRes.escalatedToThreat) {
            warnings.add("Scam keyword(s) spotted: ${intentRes.matchedKeywords.joinToString(", ")}")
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