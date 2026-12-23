package com.voxtrace.app

import android.annotation.SuppressLint
import android.graphics.Color
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.voxtrace.app.audio.AudioDecoder
import com.voxtrace.app.audio.FeatureExtractor
import com.voxtrace.app.ml.OnnxInferenceEngine
import com.voxtrace.app.vault.FamilyVaultManager
import com.voxtrace.app.vault.VaultVerificationResult
import java.util.concurrent.Executors
import kotlin.math.sqrt

class FamilyVaultActivity : AppCompatActivity() {

    private val worker = Executors.newSingleThreadExecutor()
    private lateinit var vaultManager: FamilyVaultManager
    private lateinit var etMemberName: EditText
    private lateinit var spRelationship: Spinner
    private lateinit var tvVaultCountdown: TextView
    private lateinit var tvVaultVolumeHint: TextView
    private lateinit var btnEnroll5s: Button
    private lateinit var btnVerifyPickFile: Button
    private lateinit var btnVerifyRecord5s: Button
    private lateinit var cardVaultResult: LinearLayout
    private lateinit var tvVaultResultEn: TextView
    private lateinit var tvVaultResultMl: TextView
    private lateinit var tvVaultDetailEn: TextView
    private lateinit var tvVaultDetailMl: TextView
    private lateinit var containerProfiles: LinearLayout

    private val pickAudioLauncher =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) verifyAudioUri(uri)
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_family_vault)

        vaultManager = FamilyVaultManager(applicationContext)

        etMemberName = findViewById(R.id.etMemberName)
        spRelationship = findViewById(R.id.spRelationship)
        tvVaultCountdown = findViewById(R.id.tvVaultCountdown)
        tvVaultVolumeHint = findViewById(R.id.tvVaultVolumeHint)
        btnEnroll5s = findViewById(R.id.btnEnroll5s)
        btnVerifyPickFile = findViewById(R.id.btnVerifyPickFile)
        btnVerifyRecord5s = findViewById(R.id.btnVerifyRecord5s)
        cardVaultResult = findViewById(R.id.cardVaultResult)
        tvVaultResultEn = findViewById(R.id.tvVaultResultEn)
        tvVaultResultMl = findViewById(R.id.tvVaultResultMl)
        tvVaultDetailEn = findViewById(R.id.tvVaultDetailEn)
        tvVaultDetailMl = findViewById(R.id.tvVaultDetailMl)
        containerProfiles = findViewById(R.id.containerProfiles)

        val roles = listOf("Mother", "Father", "Son", "Daughter", "Spouse", "Sibling", "Other")
        spRelationship.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_dropdown_item, roles)

        btnEnroll5s.setOnClickListener {
            val name = etMemberName.text.toString().trim()
            if (name.isEmpty()) {
                Toast.makeText(this, "Enter family member name first.", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            val role = spRelationship.selectedItem.toString()
            recordFiveSeconds { pcm -> enrollFromPcm(name, role, pcm) }
        }

        btnVerifyPickFile.setOnClickListener {
            pickAudioLauncher.launch("audio/*")
        }

        btnVerifyRecord5s.setOnClickListener {
            recordFiveSeconds { pcm -> verifyFromPcm(pcm) }
        }

        refreshProfileList()
    }

    @SuppressLint("MissingPermission")
    private fun recordFiveSeconds(onComplete: (FloatArray) -> Unit) {
        btnEnroll5s.isEnabled = false
        btnVerifyRecord5s.isEnabled = false
        btnVerifyPickFile.isEnabled = false

        worker.execute {
            val sr = AudioDecoder.TARGET_SAMPLE_RATE
            val targetSamples = sr * 5
            val recorded = FloatArray(targetSamples)
            var written = 0
            val minBuf = AudioRecord.getMinBufferSize(
                sr,
                AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT
            )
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
                val chunk = ShortArray(1600) // 100 ms
                var lastSecShown = -1
                while (written < targetSamples) {
                    val count = recorder.read(chunk, 0, minOf(chunk.size, targetSamples - written))
                    if (count > 0) {
                        var sumSq = 0.0
                        for (i in 0 until count) {
                            val f = chunk[i] / 32768.0f
                            recorded[written + i] = f
                            sumSq += f * f
                        }
                        written += count
                        val rms = sqrt(sumSq / count).toFloat()
                        val secsLeft = ((targetSamples - written) / sr) + 1
                        if (secsLeft != lastSecShown || written % 4800 == 0) {
                            lastSecShown = secsLeft
                            val hint = when {
                                rms < 0.01f -> "Too quiet — speak louder"
                                rms > 0.65f -> "Too loud — step back slightly"
                                else -> "Good volume"
                            }
                            runOnUiThread {
                                tvVaultCountdown.text = "Recording... $secsLeft"
                                tvVaultVolumeHint.text = "Mic Quality: $hint"
                            }
                        }
                    }
                }
                runOnUiThread {
                    tvVaultCountdown.text = "Captured 5.0s! Processing..."
                }
                onComplete(recorded)
            } catch (e: Exception) {
                runOnUiThread {
                    tvVaultCountdown.text = "Recording failed: ${e.message}"
                    setButtonsEnabled(true)
                }
            } finally {
                try { recorder?.stop() } catch (_: Exception) {}
                try { recorder?.release() } catch (_: Exception) {}
            }
        }
    }

    private fun enrollFromPcm(name: String, role: String, pcm: FloatArray) {
        try {
            val clip = AudioDecoder.fromPcmBuffer(pcm)
            val features = FeatureExtractor(AudioDecoder.TARGET_SAMPLE_RATE).extract(clip.pcm16k)
            vaultManager.enrollProfile(name, role, features)
            runOnUiThread {
                tvVaultCountdown.text = "Saved $name ($role) in Encrypted Vault!"
                tvVaultVolumeHint.text = clip.qualityMessage
                etMemberName.setText("")
                refreshProfileList()
                setButtonsEnabled(true)
            }
        } catch (e: Exception) {
            runOnUiThread {
                tvVaultCountdown.text = "Enrollment error: ${e.message}"
                setButtonsEnabled(true)
            }
        }
    }

    private fun verifyAudioUri(uri: Uri) {
        setButtonsEnabled(false)
        worker.execute {
            try {
                val clip = AudioDecoder.decodeUri(applicationContext, uri)
                verifyFromPcm(clip.pcm16k)
            } catch (e: Exception) {
                runOnUiThread {
                    Toast.makeText(this, "Error: ${e.message}", Toast.LENGTH_LONG).show()
                    setButtonsEnabled(true)
                }
            }
        }
    }

    private fun verifyFromPcm(pcm: FloatArray) {
        var engine: OnnxInferenceEngine? = null
        try {
            val clip = AudioDecoder.fromPcmBuffer(pcm)
            val features = FeatureExtractor(AudioDecoder.TARGET_SAMPLE_RATE).extract(clip.pcm16k)
            engine = OnnxInferenceEngine(applicationContext)
            val lang = ForensicMonitorService.activeLanguage
            val onnxRes = engine.predict(features, lang)
            val verdict = vaultManager.verifyAgainstVault(features, onnxRes.syntheticProbability)
            runOnUiThread {
                renderResult(verdict)
                tvVaultCountdown.text = "Verification complete."
                setButtonsEnabled(true)
            }
        } catch (e: Exception) {
            runOnUiThread {
                Toast.makeText(this, "Verify error: ${e.message}", Toast.LENGTH_LONG).show()
                setButtonsEnabled(true)
            }
        } finally {
            engine?.close()
        }
    }

    private fun renderResult(res: VaultVerificationResult) {
        cardVaultResult.visibility = View.VISIBLE
        val bg = when {
            res.isLikelyClone -> "#FEE2E2"
            res.isIdentityMatch -> "#DCFCE7"
            else -> "#FEF3C7"
        }
        val fg = when {
            res.isLikelyClone -> "#991B1B"
            res.isIdentityMatch -> "#166534"
            else -> "#92400E"
        }
        cardVaultResult.setBackgroundColor(Color.parseColor(bg))
        tvVaultResultEn.setTextColor(Color.parseColor(fg))
        tvVaultResultMl.setTextColor(Color.parseColor(fg))
        tvVaultResultEn.text = res.headlineEn
        tvVaultResultMl.text = res.headlineMl
        tvVaultDetailEn.text = res.detailEn
        tvVaultDetailMl.text = res.detailMl
    }

    private fun refreshProfileList() {
        containerProfiles.removeAllViews()
        val profiles = vaultManager.getProfiles()
        if (profiles.isEmpty()) {
            val tv = TextView(this).apply {
                text = "No trusted voices saved yet."
                setTextColor(Color.parseColor("#64748B"))
                textSize = 14f
            }
            containerProfiles.addView(tv)
            return
        }
        for (p in profiles) {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setBackgroundColor(Color.WHITE)
                setPadding(24, 18, 24, 18)
                val lp = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                )
                lp.bottomMargin = 12
                layoutParams = lp
            }
            val info = TextView(this).apply {
                text = "${p.name} (${p.relationship})\nF0: ${"%.0f".format(p.pitchMean)} Hz (${"%.0f".format(p.pitchMin)}–${"%.0f".format(p.pitchMax)})"
                setTextColor(Color.parseColor("#0F172A"))
                textSize = 14f
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val btnDel = Button(this).apply {
                text = "Delete"
                setBackgroundColor(Color.parseColor("#E2E8F0"))
                setTextColor(Color.parseColor("#B91C1C"))
                setOnClickListener {
                    vaultManager.deleteProfile(p.id)
                    refreshProfileList()
                }
            }
            row.addView(info)
            row.addView(btnDel)
            containerProfiles.addView(row)
        }
    }

    private fun setButtonsEnabled(enabled: Boolean) {
        btnEnroll5s.isEnabled = enabled
        btnVerifyPickFile.isEnabled = enabled
        btnVerifyRecord5s.isEnabled = enabled
    }

    override fun onDestroy() {
        worker.shutdownNow()
        super.onDestroy()
    }
}