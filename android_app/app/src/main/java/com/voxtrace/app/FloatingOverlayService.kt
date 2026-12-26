package com.voxtrace.app

import android.animation.ObjectAnimator
import android.animation.ValueAnimator
import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.media.AudioManager
import android.media.ToneGenerator
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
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
import kotlin.math.abs

class FloatingOverlayService : Service() {

    private var windowManager: WindowManager? = null
    private var overlayView: View? = null
    private var layoutParams: WindowManager.LayoutParams? = null
    private var threatPulseAnimator: ObjectAnimator? = null

    private var containerStatus: LinearLayout? = null
    private var tvStatusIcon: TextView? = null
    private var tvStatusTextEn: TextView? = null
    private var tvStatusTextMl: TextView? = null
    private var btnDismissStatus: TextView? = null
    private var btnPostCallOnly: Button? = null

    private var containerSafe: LinearLayout? = null
    private var btnDismissSafe: TextView? = null

    private var containerThreat: LinearLayout? = null
    private var tvThreatScore: TextView? = null
    private var btnDismissThreat: Button? = null

    private var isUserDismissed = false

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (!Settings.canDrawOverlays(this)) {
            stopSelf()
            return START_NOT_STICKY
        }

        val action = intent?.action ?: ACTION_SHOW_LISTENING
        if (action == ACTION_HIDE) {
            removeOverlay()
            resetAlertState()
            isUserDismissed = false
            stopSelf()
            return START_NOT_STICKY
        }

        if (action == ACTION_SHOW_LISTENING && overlayView == null) {
            isUserDismissed = false
        }

        // Critical AI threat cards always break through a previous dismiss
        if (isUserDismissed && action != ACTION_SHOW_THREAT) {
            return START_NOT_STICKY
        }

        ensureOverlayAttached()

        when (action) {
            ACTION_SHOW_LISTENING -> {
                val en = intent?.getStringExtra(EXTRA_TEXT_EN) ?: "Looking for caller voice..."
                val ml = intent?.getStringExtra(EXTRA_TEXT_ML) ?: "കോളർ ശബ്ദം പരിശോധിക്കുന്നു..."
                renderStatusState(
                    icon = "🔵",
                    en = en,
                    ml = ml,
                    bgColorHex = "#1E293B",
                    showPostCallButton = false
                )
            }

            ACTION_SHOW_AUDIO_BLOCKED -> {
                val isFollowUp = intent?.getBooleanExtra(EXTRA_IS_FOLLOW_UP, false) ?: false
                if (!isFollowUp) {
                    renderStatusState(
                        icon = "🟡",
                        en = "Call audio blocked — Tap Speakerphone",
                        ml = "ശബ്ദം കേൾക്കാനാവുന്നില്ല — സ്പീക്കർഫോൺ ഓൺ ചെയ്യുക",
                        bgColorHex = "#854D0E",
                        showPostCallButton = true
                    )
                    playSpeakerPromptInitial(applicationContext)
                } else {
                    renderStatusState(
                        icon = "🟡",
                        en = "Tap Speakerphone for live check (Post-call scan armed)",
                        ml = "തത്സമയ പരിശോധനയ്ക്ക് സ്പീക്കർ ഓൺ ചെയ്യുക",
                        bgColorHex = "#854D0E",
                        showPostCallButton = true
                    )
                    playSpeakerPromptFollowUpSoundOnly()
                }
            }

            ACTION_SHOW_POST_CALL_ARMED -> {
                renderStatusState(
                    icon = "🛡️",
                    en = "Post-call scan armed (Speaker prompt muted)",
                    ml = "കോൾ കഴിഞ്ഞാൽ പരിശോധിക്കും",
                    bgColorHex = "#334155",
                    showPostCallButton = false
                )
            }

            ACTION_SHOW_SAFE -> {
                renderSafeState()
                playFeedbackForState(applicationContext, STATE_REAL)
            }

            ACTION_SHOW_THREAT -> {
                isUserDismissed = false
                val score = intent?.getFloatExtra(EXTRA_SYNTHETIC_SCORE, 0.85f) ?: 0.85f
                renderThreatState(score)
                playFeedbackForState(applicationContext, STATE_SYNTHETIC)
            }
        }

        return START_NOT_STICKY
    }

    private fun ensureOverlayAttached() {
        if (overlayView != null) return

        val view = LayoutInflater.from(this).inflate(R.layout.overlay_alert_banner, null)

        containerStatus = view.findViewById(R.id.containerStatus)
        tvStatusIcon = view.findViewById(R.id.tvStatusIcon)
        tvStatusTextEn = view.findViewById(R.id.tvStatusTextEn)
        tvStatusTextMl = view.findViewById(R.id.tvStatusTextMl)
        btnDismissStatus = view.findViewById(R.id.btnDismissStatus)
        btnPostCallOnly = view.findViewById(R.id.btnPostCallOnly)

        containerSafe = view.findViewById(R.id.containerSafe)
        btnDismissSafe = view.findViewById(R.id.btnDismissSafe)

        containerThreat = view.findViewById(R.id.containerThreat)
        tvThreatScore = view.findViewById(R.id.tvThreatScore)
        btnDismissThreat = view.findViewById(R.id.btnDismissThreat)

        val dismissListener = View.OnClickListener {
            isUserDismissed = true
            removeOverlay()
            stopSelf()
        }
        btnDismissStatus?.setOnClickListener(dismissListener)
        btnDismissSafe?.setOnClickListener(dismissListener)
        btnDismissThreat?.setOnClickListener(dismissListener)

        btnPostCallOnly?.setOnClickListener {
            isPostCallOnlyForCurrentCall = true
            renderStatusState(
                icon = "🛡️",
                en = "Post-call scan armed (Speaker prompt muted)",
                ml = "കോൾ കഴിഞ്ഞാൽ പരിശോധിക്കും",
                bgColorHex = "#334155",
                showPostCallButton = false
            )
            Log.i(TAG, "User selected Post-Call Only — speakerphone prompts silenced for this call.")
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
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN or
                    WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.CENTER_HORIZONTAL
            x = 0
            y = 90
        }

        attachDragListener(view, params)

        try {
            windowManager?.addView(view, params)
            overlayView = view
            layoutParams = params
        } catch (e: Exception) {
            Log.e(TAG, "Failed to attach overlay: ${e.message}", e)
        }
    }

    private fun attachDragListener(target: View, params: WindowManager.LayoutParams) {
        var initialX = 0
        var initialY = 0
        var touchX = 0f
        var touchY = 0f
        var isDragging = false

        target.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    initialX = params.x
                    initialY = params.y
                    touchX = event.rawX
                    touchY = event.rawY
                    isDragging = false
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    val dx = (event.rawX - touchX).toInt()
                    val dy = (event.rawY - touchY).toInt()
                    if (abs(dx) > 6 || abs(dy) > 6) {
                        isDragging = true
                        params.x = initialX + dx
                        params.y = (initialY + dy).coerceAtLeast(24)
                        try {
                            if (overlayView != null) windowManager?.updateViewLayout(overlayView, params)
                        } catch (_: Exception) {}
                    }
                    true
                }
                MotionEvent.ACTION_UP -> isDragging
                else -> false
            }
        }
    }

    private fun renderStatusState(
        icon: String,
        en: String,
        ml: String,
        bgColorHex: String,
        showPostCallButton: Boolean
    ) {
        stopThreatPulse()
        containerSafe?.visibility = View.GONE
        containerThreat?.visibility = View.GONE
        containerStatus?.apply {
            visibility = View.VISIBLE
            setBackgroundColor(Color.parseColor(bgColorHex))
        }
        tvStatusIcon?.text = icon
        tvStatusTextEn?.text = en
        tvStatusTextMl?.text = ml
        btnPostCallOnly?.visibility = if (showPostCallButton) View.VISIBLE else View.GONE
    }

    private fun renderSafeState() {
        stopThreatPulse()
        containerStatus?.visibility = View.GONE
        containerThreat?.visibility = View.GONE
        containerSafe?.visibility = View.VISIBLE
    }

    private fun renderThreatState(syntheticScore: Float) {
        containerStatus?.visibility = View.GONE
        containerSafe?.visibility = View.GONE
        containerThreat?.visibility = View.VISIBLE
        val percent = (syntheticScore.coerceIn(0f, 1f) * 100f).toInt()
        tvThreatScore?.text = "Synthetic Risk: $percent%"
        startThreatPulse()
    }

    private fun startThreatPulse() {
        val card = containerThreat ?: return
        if (threatPulseAnimator?.isRunning == true) return
        threatPulseAnimator = ObjectAnimator.ofFloat(card, View.ALPHA, 1.0f, 0.72f).apply {
            duration = 550L
            repeatMode = ValueAnimator.REVERSE
            repeatCount = ValueAnimator.INFINITE
            start()
        }
    }

    private fun stopThreatPulse() {
        threatPulseAnimator?.cancel()
        threatPulseAnimator = null
        containerThreat?.alpha = 1.0f
    }

    private fun removeOverlay() {
        stopThreatPulse()
        val view = overlayView ?: return
        try {
            windowManager?.removeView(view)
        } catch (_: Exception) {
        } finally {
            overlayView = null
            layoutParams = null
        }
    }

    override fun onDestroy() {
        removeOverlay()
        resetAlertState()
        super.onDestroy()
    }

    companion object {
        private const val TAG = "VoxTrace-Overlay"

        const val ACTION_SHOW_LISTENING = "com.voxtrace.app.OVERLAY_LISTENING"
        const val ACTION_SHOW_AUDIO_BLOCKED = "com.voxtrace.app.OVERLAY_AUDIO_BLOCKED"
        const val ACTION_SHOW_POST_CALL_ARMED = "com.voxtrace.app.OVERLAY_POST_CALL_ARMED"
        const val ACTION_SHOW_SAFE = "com.voxtrace.app.OVERLAY_SAFE"
        const val ACTION_SHOW_THREAT = "com.voxtrace.app.OVERLAY_THREAT"
        const val ACTION_HIDE = "com.voxtrace.app.OVERLAY_HIDE"

        const val EXTRA_SYNTHETIC_SCORE = "extra_synthetic_score"
        const val EXTRA_TEXT_EN = "extra_text_en"
        const val EXTRA_TEXT_ML = "extra_text_ml"
        const val EXTRA_IS_FOLLOW_UP = "extra_is_follow_up"

        const val STATE_REAL = "REAL"
        const val STATE_SYNTHETIC = "SYNTHETIC"
        const val STATE_UNCERTAIN = "UNCERTAIN"

        @Volatile
        var isPostCallOnlyForCurrentCall: Boolean = false

        private var lastAlertState: String = ""
        private var lastAlertTimeMs: Long = 0L
        private const val ALERT_COOLDOWN_MS = 4500L
        private val mainHandler = Handler(Looper.getMainLooper())

        fun showListening(
            context: Context,
            en: String = "Looking for caller voice...",
            ml: String = "കോളർ ശബ്ദം പരിശോധിക്കുന്നു..."
        ) {
            safeStartService(
                context,
                Intent(context, FloatingOverlayService::class.java).apply {
                    action = ACTION_SHOW_LISTENING
                    putExtra(EXTRA_TEXT_EN, en)
                    putExtra(EXTRA_TEXT_ML, ml)
                }
            )
        }

        fun showAudioBlocked(context: Context, isFollowUp: Boolean) {
            if (isPostCallOnlyForCurrentCall) return
            safeStartService(
                context,
                Intent(context, FloatingOverlayService::class.java).apply {
                    action = ACTION_SHOW_AUDIO_BLOCKED
                    putExtra(EXTRA_IS_FOLLOW_UP, isFollowUp)
                }
            )
        }

        fun showSafe(context: Context) {
            safeStartService(
                context,
                Intent(context, FloatingOverlayService::class.java).apply {
                    action = ACTION_SHOW_SAFE
                }
            )
        }

        fun showThreat(context: Context, syntheticScore: Float) {
            safeStartService(
                context,
                Intent(context, FloatingOverlayService::class.java).apply {
                    action = ACTION_SHOW_THREAT
                    putExtra(EXTRA_SYNTHETIC_SCORE, syntheticScore)
                }
            )
        }

        fun hide(context: Context) {
            resetAlertState()
            try {
                context.startService(
                    Intent(context, FloatingOverlayService::class.java).apply {
                        action = ACTION_HIDE
                    }
                )
            } catch (_: Exception) {}
        }

        fun resetAlertState() {
            lastAlertState = ""
            lastAlertTimeMs = 0L
            isPostCallOnlyForCurrentCall = false
        }

        fun playFeedbackForState(context: Context, state: String) {
            val now = System.currentTimeMillis()
            if (state == lastAlertState && (now - lastAlertTimeMs) < ALERT_COOLDOWN_MS) return
            lastAlertState = state
            lastAlertTimeMs = now

            when (state) {
                STATE_REAL -> playTone(durationMs = 150, volume = 70, tone = ToneGenerator.TONE_PROP_BEEP)
                STATE_SYNTHETIC -> vibratePattern(context, longArrayOf(0L, 600L, 250L, 600L, 250L, 600L))
                STATE_UNCERTAIN -> playTone(durationMs = 70, volume = 35, tone = ToneGenerator.TONE_PROP_ACK)
            }
        }

        /** Initial Speakerphone Prompt: 3 short taps + 1 gentle double-chime (~650 ms total). */
        private fun playSpeakerPromptInitial(context: Context) {
            vibratePattern(context, longArrayOf(0L, 150L, 100L, 150L, 100L, 150L))
            playTone(durationMs = 200, volume = 50, tone = ToneGenerator.TONE_PROP_BEEP2)
        }

        /** Follow-up Speakerphone Reminder (10s later, once only): sound only, no vibration. */
        private fun playSpeakerPromptFollowUpSoundOnly() {
            playTone(durationMs = 150, volume = 40, tone = ToneGenerator.TONE_PROP_ACK)
        }

        private fun playTone(durationMs: Int, volume: Int, tone: Int) {
            try {
                val toneGen = ToneGenerator(AudioManager.STREAM_VOICE_CALL, volume)
                toneGen.startTone(tone, durationMs)
                mainHandler.postDelayed({
                    try { toneGen.release() } catch (_: Exception) {}
                }, (durationMs + 100).toLong())
            } catch (_: Exception) {}
        }

        private fun vibratePattern(context: Context, pattern: LongArray) {
            val vibrator = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = context.getSystemService(Context.VIBRATOR_MANAGER_SERVICE) as VibratorManager
                vm.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                context.getSystemService(Context.VIBRATOR_SERVICE) as Vibrator
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                vibrator.vibrate(VibrationEffect.createWaveform(pattern, -1))
            } else {
                @Suppress("DEPRECATION")
                vibrator.vibrate(pattern, -1)
            }
        }

        private fun safeStartService(context: Context, intent: Intent) {
            if (!Settings.canDrawOverlays(context)) return
            try {
                context.startService(intent)
            } catch (e: Exception) {
                Log.w(TAG, "Unable to start overlay service: ${e.message}")
            }
        }
    }
}