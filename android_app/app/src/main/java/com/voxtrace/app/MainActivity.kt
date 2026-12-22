package com.voxtrace.app

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Color
import android.os.Build
import android.os.Bundle
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

class MainActivity : AppCompatActivity() {

    private var isMonitoring = false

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

    override fun onDestroy() {
        ForensicMonitorService.liveListener = null
        CallStateReceiver.unregisterListener(this)
        super.onDestroy()
    }
}