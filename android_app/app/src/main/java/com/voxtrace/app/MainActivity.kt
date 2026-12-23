package com.voxtrace.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.Settings
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private var isMonitoring = false
    private val mainHandler = Handler(Looper.getMainLooper())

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