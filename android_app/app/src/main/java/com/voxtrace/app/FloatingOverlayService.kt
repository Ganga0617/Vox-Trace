package com.voxtrace.app

import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.PixelFormat
import android.os.Build
import android.os.IBinder
import android.os.VibrationEffect
import android.os.Vibrator
import android.os.VibratorManager
import android.provider.Settings
import android.util.Log
import android.view.Gravity
import android.view.LayoutInflater
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView

class FloatingOverlayService : Service() {

    companion object {
        private const val TAG = "VoxTrace-Overlay"

        const val ACTION_SHOW_SAFE = "com.voxtrace.app.ACTION_OVERLAY_SAFE"
        const val ACTION_SHOW_THREAT = "com.voxtrace.app.ACTION_OVERLAY_THREAT"
        const val ACTION_HIDE = "com.voxtrace.app.ACTION_OVERLAY_HIDE"
        const val EXTRA_RISK_SCORE = "extra_risk_score"

        const val THREAT_THRESHOLD = 0.65f
        private const val VIBRATION_COOLDOWN_MS = 6_000L

        fun showSafe(context: Context) {
            if (!Settings.canDrawOverlays(context)) return
            val intent = Intent(context, FloatingOverlayService::class.java).apply {
                action = ACTION_SHOW_SAFE
            }
            context.startService(intent)
        }

        fun showThreat(context: Context, riskScore: Float) {
            if (!Settings.canDrawOverlays(context)) return
            val intent = Intent(context, FloatingOverlayService::class.java).apply {
                action = ACTION_SHOW_THREAT
                putExtra(EXTRA_RISK_SCORE, riskScore)
            }
            context.startService(intent)
        }

        fun hide(context: Context) {
            val intent = Intent(context, FloatingOverlayService::class.java).apply {
                action = ACTION_HIDE
            }
            context.startService(intent)
        }
    }

    private var windowManager: WindowManager? = null
    private var overlayView: View? = null
    private var layoutParams: WindowManager.LayoutParams? = null

    private var containerSafe: LinearLayout? = null
    private var containerThreat: LinearLayout? = null
    private var tvThreatScore: TextView? = null
    private var flashAnimator: ObjectAnimator? = null
    private var lastVibrationTimeMs = 0L

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(WINDOW_SERVICE) as WindowManager
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (!Settings.canDrawOverlays(this)) {
            Log.w(TAG, "SYSTEM_ALERT_WINDOW permission not granted — cannot show overlay.")
            stopSelf()
            return START_NOT_STICKY
        }

        when (intent?.action) {
            ACTION_SHOW_SAFE -> {
                ensureOverlayAttached()
                renderSafeState()
            }
            ACTION_SHOW_THREAT -> {
                val score = intent.getFloatExtra(EXTRA_RISK_SCORE, 0.85f)
                ensureOverlayAttached()
                renderThreatState(score)
            }
            ACTION_HIDE -> {
                removeOverlay()
                stopSelf()
            }
        }
        return START_NOT_STICKY
    }

    @SuppressLint("InflateParams", "ClickableViewAccessibility")
    private fun ensureOverlayAttached() {
        if (overlayView != null) return

        val view = LayoutInflater.from(this).inflate(R.layout.overlay_alert_banner, null)
        overlayView = view

        containerSafe = view.findViewById(R.id.containerSafe)
        containerThreat = view.findViewById(R.id.containerThreat)
        tvThreatScore = view.findViewById(R.id.tvThreatScore)

        view.findViewById<TextView>(R.id.btnDismissSafe).setOnClickListener {
            removeOverlay()
            stopSelf()
        }
        view.findViewById<Button>(R.id.btnDismissThreat).setOnClickListener {
            removeOverlay()
            stopSelf()
        }

        val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        } else {
            @Suppress("DEPRECATION")
            WindowManager.LayoutParams.TYPE_PHONE
        }

        val params = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayType,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            x = 0
            y = 140
        }
        layoutParams = params

        // Approved Suggestion 1: Make the overlay draggable so it never blocks dialer buttons
        var initialX = 0
        var initialY = 0
        var initialTouchX = 0f
        var initialTouchY = 0f
        view.setOnTouchListener { _, event ->
            val lp = layoutParams ?: return@setOnTouchListener false
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = lp.x
                    initialY = lp.y
                    initialTouchX = event.rawX
                    initialTouchY = event.rawY
                    false
                }
                MotionEvent.ACTION_MOVE -> {
                    lp.x = initialX + (event.rawX - initialTouchX).toInt()
                    lp.y = initialY + (event.rawY - initialTouchY).toInt()
                    try {
                        windowManager?.updateViewLayout(view, lp)
                    } catch (_: Exception) {}
                    true
                }
                else -> false
            }
        }

        windowManager?.addView(view, params)
        Log.i(TAG, "Floating overlay attached (TYPE_APPLICATION_OVERLAY).")
    }

    private fun renderSafeState() {
        stopFlashing()
        containerThreat?.visibility = View.GONE
        containerSafe?.visibility = View.VISIBLE
        containerSafe?.alpha = 1f
        Log.i(TAG, "Overlay state: SAFE (Green shield).")
    }

    private fun renderThreatState(riskScore: Float) {
        containerSafe?.visibility = View.GONE
        containerThreat?.visibility = View.VISIBLE
        val pct = (riskScore.coerceIn(0f, 1f) * 100).toInt()
        tvThreatScore?.text = "Synthetic Risk: $pct%"

        startFlashing()
        triggerThreePulseVibration()
        Log.w(TAG, "Overlay state: THREAT (Red card, risk=$pct%).")
    }

    // Approved Suggestion 3: Lightweight GPU-friendly alpha pulse animation
    private fun startFlashing() {
        if (flashAnimator?.isRunning == true) return
        val target = containerThreat ?: return
        flashAnimator = ObjectAnimator.ofFloat(target, View.ALPHA, 1f, 0.55f).apply {
            duration = 450L
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            start()
        }
    }

    private fun stopFlashing() {
        flashAnimator?.cancel()
        flashAnimator = null
        containerThreat?.alpha = 1f
    }

    // Distinct 3-pulse haptic vibration with cooldown to prevent nonstop buzzing
    private fun triggerThreePulseVibration() {
        val now = System.currentTimeMillis()
        if (now - lastVibrationTimeMs < VIBRATION_COOLDOWN_MS) return
        lastVibrationTimeMs = now

        val pattern = longArrayOf(0, 220, 120, 220, 120, 320)
        val vibrator: Vibrator? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            val manager = getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
            manager.defaultVibrator
        } else {
            @Suppress("DEPRECATION")
            getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
        }

        if (vibrator?.hasVibrator() == true) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(pattern, -1)
            }
            Log.i(TAG, "Triggered 3-pulse haptic alert vibration.")
        }
    }

    private fun removeOverlay() {
        stopFlashing()
        overlayView?.let { view ->
            try {
                windowManager?.removeView(view)
                Log.i(TAG, "Floating overlay removed cleanly.")
            } catch (_: Exception) {}
        }
        overlayView = null
        containerSafe = null
        containerThreat = null
        tvThreatScore = null
    }

    override fun onDestroy() {
        removeOverlay()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}