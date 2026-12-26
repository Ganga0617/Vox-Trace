package com.voxtrace.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.CheckBox
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat
import com.voxtrace.app.audio.CallRecordingWatcher
import com.voxtrace.app.util.FeedbackLogger

class MainActivity : AppCompatActivity() {

    private var isMonitoring = false
    private val mainHandler = Handler(Looper.getMainLooper())
    private lateinit var tvFeedbackCount: TextView

    private val requestNotificationPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { /* Handled gracefully */ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            if (ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS)
                != PackageManager.PERMISSION_GRANTED
            ) {
                requestNotificationPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
            }
        }

        val cardLiveStatus = findViewById<LinearLayout>(R.id.cardLiveStatus)
        val tvLiveVerdict = findViewById<TextView>(R.id.tvLiveVerdict)
        val tvLiveMetrics = findViewById<TextView>(R.id.tvLiveMetrics)
        val btnModelEn = findViewById<Button>(R.id.btnModelEn)
        val btnModelMl = findViewById<Button>(R.id.btnModelMl)
        val btnToggleLive = findViewById<Button>(R.id.btnToggleLive)
        val btnTestSafeOverlay = findViewById<Button>(R.id.btnTestSafeOverlay)
        val btnTestThreatOverlay = findViewById<Button>(R.id.btnTestThreatOverlay)

        tvFeedbackCount = findViewById(R.id.tvFeedbackCount)
        val btnLogFeedback = findViewById<Button>(R.id.btnLogFeedback)
        val btnExportFeedbackCsv = findViewById<Button>(R.id.btnExportFeedbackCsv)
        refreshFeedbackCount()

        // Day 24 & Day 25 Hub Navigation
        findViewById<Button>(R.id.btnNavSingle).setOnClickListener {
            startActivity(Intent(this, SingleAnalyzeActivity::class.java))
        }
        findViewById<Button>(R.id.btnNavDual).setOnClickListener {
            startActivity(Intent(this, DualCompareActivity::class.java))
        }
        findViewById<Button>(R.id.btnNavVault).setOnClickListener {
            startActivity(Intent(this, FamilyVaultActivity::class.java))
        }
        findViewById<Button>(R.id.btnNavLiveTracker).setOnClickListener {
            startActivity(Intent(this, LiveTrackerActivity::class.java))
        }

        btnModelEn.setOnClickListener {
            ForensicMonitorService.activeLanguage = "english"
            btnModelEn.setBackgroundColor(Color.parseColor("#2563EB"))
            btnModelEn.setTextColor(Color.WHITE)
            btnModelMl.setBackgroundColor(Color.parseColor("#CBD5E1"))
            btnModelMl.setTextColor(Color.parseColor("#0F172A"))
        }

        btnModelMl.setOnClickListener {
            ForensicMonitorService.activeLanguage = "malayalam"
            btnModelMl.setBackgroundColor(Color.parseColor("#2563EB"))
            btnModelMl.setTextColor(Color.WHITE)
            btnModelEn.setBackgroundColor(Color.parseColor("#CBD5E1"))
            btnModelEn.setTextColor(Color.parseColor("#0F172A"))
        }

        btnToggleLive.setOnClickListener {
            if (!isMonitoring) {
                ForensicMonitorService.startService(this)
                isMonitoring = true
                btnToggleLive.text = "■ Stop Live Mic Test"
                btnToggleLive.setBackgroundColor(Color.parseColor("#DC2626"))
                tvLiveVerdict.text = "Listening... (Filling 2.5s buffer)"
            } else {
                ForensicMonitorService.stopService(this)
                isMonitoring = false
                btnToggleLive.text = "▶ Start Live Mic Test"
                btnToggleLive.setBackgroundColor(Color.parseColor("#16A34A"))
                cardLiveStatus.setBackgroundColor(Color.parseColor("#E2E8F0"))
                tvLiveVerdict.text = "Standby — Ready"
                tvLiveMetrics.text = "Risk: -- | Inference: -- ms"
            }
        }

        btnTestSafeOverlay.setOnClickListener {
            if (!ensureOverlayPermission()) return@setOnClickListener
            Toast.makeText(this, "Safe shield in 3s — switch to Dialer!", Toast.LENGTH_SHORT).show()
            mainHandler.postDelayed({
                FloatingOverlayService.showSafe(applicationContext)
            }, 3_000L)
        }

        btnTestThreatOverlay.setOnClickListener {
            if (!ensureOverlayPermission()) return@setOnClickListener
            Toast.makeText(this, "Threat alert in 3s — switch to Dialer!", Toast.LENGTH_SHORT).show()
            mainHandler.postDelayed({
                FloatingOverlayService.showThreat(applicationContext, 0.88f)
            }, 3_000L)
        }

        btnLogFeedback.setOnClickListener { showFeedbackDialog() }
        btnExportFeedbackCsv.setOnClickListener {
            val count = FeedbackLogger.getEntryCount(this)
            if (count <= 0) {
                Toast.makeText(
                    this,
                    "No feedback saved yet. Tap 'Give Feedback' first.",
                    Toast.LENGTH_SHORT
                ).show()
            } else {
                FeedbackLogger.shareFeedbackCsv(this)
            }
        }

        ForensicMonitorService.liveListener = { update ->
            runOnUiThread {
                if (update.isSilent) {
                    cardLiveStatus.setBackgroundColor(Color.parseColor("#E2E8F0"))
                    tvLiveVerdict.text = "Window #${update.windowIndex} • Silent (Skipped)"
                    tvLiveMetrics.text = "VAD Gate Active • CPU Saved"
                } else {
                    val bgColor = when (update.triageZone) {
                        "REAL" -> "#DCFCE7"
                        "SYNTHETIC" -> "#FEE2E2"
                        else -> "#FEF3C7"
                    }
                    cardLiveStatus.setBackgroundColor(Color.parseColor(bgColor))
                    tvLiveVerdict.text = "${update.triageZone} (${update.language})"
                    tvLiveMetrics.text = "Raw: ${"%.2f".format(update.rawProbability)} | " +
                            "Avg3: ${"%.2f".format(update.smoothedProbability)} | " +
                            "Inference: ${"%.1f".format(update.inferenceTimeMs)} ms"
                }
            }
        }

        CallStateReceiver.registerListener(this)
        handlePostCallReportIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handlePostCallReportIntent(intent)
    }

    private fun handlePostCallReportIntent(incomingIntent: Intent?) {
        if (incomingIntent?.getBooleanExtra(CallRecordingWatcher.EXTRA_SHOW_POST_CALL_REPORT, false) != true) {
            return
        }

        val title = incomingIntent.getStringExtra(CallRecordingWatcher.EXTRA_POST_CALL_TITLE)
            ?: "Last Call Analysis"
        val details = incomingIntent.getStringExtra(CallRecordingWatcher.EXTRA_POST_CALL_DETAILS)
            ?: "No details available."

        // Clear the flag so rotating the screen doesn't re-open the dialog
        incomingIntent.removeExtra(CallRecordingWatcher.EXTRA_SHOW_POST_CALL_REPORT)

        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(details)
            .setPositiveButton("Close / അടയ്ക്കുക", null)
            .show()
    }

    private fun showFeedbackDialog() {
        val scroll = ScrollView(this)
        val container = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(48, 28, 48, 12)
        }
        scroll.addView(container)

        val isDarkMode = (resources.configuration.uiMode and Configuration.UI_MODE_NIGHT_MASK) ==
                Configuration.UI_MODE_NIGHT_YES
        val labelColor = if (isDarkMode) Color.parseColor("#E2E8F0") else Color.parseColor("#334155")

        fun addLabel(text: String) {
            container.addView(
                TextView(this).apply {
                    this.text = text
                    textSize = 14f
                    setTextColor(labelColor)
                    setPadding(0, 14, 0, 4)
                }
            )
        }

        fun makeSpinner(options: Array<String>): Spinner = Spinner(this).apply {
            adapter = ArrayAdapter(
                this@MainActivity,
                android.R.layout.simple_spinner_dropdown_item,
                options
            )
        }

        addLabel("Age Group / പ്രായപരിധി")
        val spAge = makeSpinner(arrayOf("18-30", "31-50", "51-65", "65+"))
        container.addView(spAge)

        addLabel("Clip Language / ഭാഷ")
        val spLang = makeSpinner(arrayOf("Malayalam", "English", "Mixed"))
        container.addView(spLang)

        addLabel("Your Guess by Ear / നിങ്ങളുടെ അനുമാനം")
        val spGuess = makeSpinner(arrayOf("Human", "AI", "Unsure"))
        container.addView(spGuess)

        addLabel("VoxTrace Verdict / ആപ്പിന്റെ ഫലം")
        val spVerdict = makeSpinner(arrayOf("REAL", "SYNTHETIC", "UNCERTAIN"))
        container.addView(spVerdict)

        val cbChanged = CheckBox(this).apply {
            text = "VoxTrace changed my judgment\n(ആപ്പ് എന്റെ തീരുമാനം മാറ്റി)"
            setTextColor(labelColor)
            setPadding(0, 14, 0, 8)
        }
        container.addView(cbChanged)

        addLabel("Ease of Use (1 = Confusing, 5 = Very Easy)")
        val spRating = makeSpinner(arrayOf("5", "4", "3", "2", "1"))
        container.addView(spRating)

        addLabel("Short Note (optional) / അഭിപ്രായം")
        val etNote = EditText(this).apply {
            hint = "e.g., Clear alert for parents"
            setTextColor(labelColor)
            setHintTextColor(if (isDarkMode) Color.parseColor("#94A3B8") else Color.parseColor("#64748B"))
            minLines = 2
        }
        container.addView(etNote)

        AlertDialog.Builder(this)
            .setTitle("📝 Pilot Feedback / അഭിപ്രായം")
            .setView(scroll)
            .setPositiveButton("Save / സേവ് ചെയ്യുക") { _, _ ->
                FeedbackLogger.logEntry(
                    context = this,
                    ageGroup = spAge.selectedItem.toString(),
                    language = spLang.selectedItem.toString(),
                    earGuess = spGuess.selectedItem.toString(),
                    voxtraceVerdict = spVerdict.selectedItem.toString(),
                    changedJudgment = cbChanged.isChecked,
                    easeRating = spRating.selectedItem.toString().toInt(),
                    note = etNote.text.toString()
                )
                refreshFeedbackCount()
                Toast.makeText(
                    this,
                    "Feedback saved offline! (voxtrace_pilot_feedback.csv)",
                    Toast.LENGTH_LONG
                ).show()
            }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private fun refreshFeedbackCount() {
        val count = FeedbackLogger.getEntryCount(this)
        tvFeedbackCount.text = "Pilot Feedback Logged: $count entries (Offline CSV)"
    }

    private fun ensureOverlayPermission(): Boolean {
        if (Settings.canDrawOverlays(this)) return true
        Toast.makeText(this, "Enable 'Display over other apps' for VoxTrace", Toast.LENGTH_LONG).show()
        startActivity(
            Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
        )
        return false
    }

    override fun onDestroy() {
        mainHandler.removeCallbacksAndMessages(null)
        ForensicMonitorService.liveListener = null
        CallStateReceiver.unregisterListener(this)
        super.onDestroy()
    }
}