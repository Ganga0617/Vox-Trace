package com.voxtrace.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import com.voxtrace.app.audio.CallRecordingWatcher
import com.voxtrace.app.audio.LiveAudioStreamManager
import com.voxtrace.app.audio.LiveScoreUpdate
import java.util.concurrent.atomic.AtomicBoolean

class ForensicMonitorService : Service() {

    companion object {
        private const val TAG = "VoxTrace-Service"
        private const val CHANNEL_ID = "voxtrace_call_protection_channel"
        private const val NOTIFICATION_ID = 2001

        const val ACTION_START = "com.voxtrace.app.ACTION_START_MONITOR"
        const val ACTION_STOP = "com.voxtrace.app.ACTION_STOP_MONITOR"

        private const val SILENT_WINDOWS_INITIAL_PROMPT = 6    // ~3.0 s of RMS=0.0000
        private const val SILENT_WINDOWS_FOLLOW_UP = 26        // ~13.0 s total (10s after initial prompt)
        private const val MIN_VOICED_FOR_VERDICT = 2           // ~3.0–3.5 s voiced audio (within first 5s)

        private val isRunning = AtomicBoolean(false)

        @Volatile
        var activeLanguage: String = "english"

        @Volatile
        var liveListener: ((LiveScoreUpdate) -> Unit)? = null

        fun startService(context: Context) {
            val intent = Intent(context, ForensicMonitorService::class.java).apply {
                action = ACTION_START
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stopService(context: Context) {
            val intent = Intent(context, ForensicMonitorService::class.java).apply {
                action = ACTION_STOP
            }
            context.startService(intent)
        }
    }

    private var streamManager: LiveAudioStreamManager? = null
    private var consecutiveSilentWindows = 0
    private var voicedWindowsEvaluated = 0
    private var initialSpeakerPromptSent = false
    private var followUpReminderSent = false

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                CallRecordingWatcher.onCallEnded(applicationContext, activeLanguage)
                teardownAndStop()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                if (isRunning.compareAndSet(false, true)) {
                    resetCounters()
                    FloatingOverlayService.resetAlertState()
                    promoteToForeground()
                    CallRecordingWatcher.armForCall(applicationContext)
                    FloatingOverlayService.showListening(applicationContext)
                    startLiveAudioPipeline()
                } else {
                    streamManager?.activeLanguage = activeLanguage
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun startLiveAudioPipeline() {
        streamManager = LiveAudioStreamManager(applicationContext).apply {
            activeLanguage = ForensicMonitorService.activeLanguage
            onScoreUpdate = { update ->
                handleOverlayAndFeedback(update)
                liveListener?.invoke(update)
            }
            start()
        }
    }

    private fun handleOverlayAndFeedback(update: LiveScoreUpdate) {
        if (update.isSilent) {
            consecutiveSilentWindows++
            if (voicedWindowsEvaluated == 0 && !FloatingOverlayService.isPostCallOnlyForCurrentCall) {
                when {
                    consecutiveSilentWindows >= SILENT_WINDOWS_FOLLOW_UP && !followUpReminderSent -> {
                        followUpReminderSent = true
                        FloatingOverlayService.showAudioBlocked(applicationContext, isFollowUp = true)
                    }
                    consecutiveSilentWindows >= SILENT_WINDOWS_INITIAL_PROMPT && !initialSpeakerPromptSent -> {
                        initialSpeakerPromptSent = true
                        FloatingOverlayService.showAudioBlocked(applicationContext, isFollowUp = false)
                    }
                }
            }
            return
        }

        // Voiced speech reached the ONNX model
        consecutiveSilentWindows = 0
        voicedWindowsEvaluated++

        if (voicedWindowsEvaluated < MIN_VOICED_FOR_VERDICT) {
            FloatingOverlayService.showListening(
                applicationContext,
                en = "Analyzing caller voice...",
                ml = "ശബ്ദം വിശകലനം ചെയ്യുന്നു..."
            )
            return
        }

        when (update.triageZone) {
            "SYNTHETIC" -> FloatingOverlayService.showThreat(applicationContext, update.smoothedProbability)
            "REAL" -> FloatingOverlayService.showSafe(applicationContext)
            else -> {
                FloatingOverlayService.showListening(
                    applicationContext,
                    en = "Uncertain — Checking voice... (${(update.smoothedProbability * 100).toInt()}%)",
                    ml = "സംശയാസ്പദം — ശബ്ദം പരിശോധിക്കുന്നു..."
                )
                FloatingOverlayService.playFeedbackForState(
                    applicationContext,
                    FloatingOverlayService.STATE_UNCERTAIN
                )
            }
        }
    }

    private fun resetCounters() {
        consecutiveSilentWindows = 0
        voicedWindowsEvaluated = 0
        initialSpeakerPromptSent = false
        followUpReminderSent = false
    }

    private fun promoteToForeground() {
        val notification = buildNotification()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIFICATION_ID,
                notification,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE
            )
        } else {
            startForeground(NOTIFICATION_ID, notification)
        }
    }

    private fun buildNotification(): Notification {
        val openIntent = PendingIntent.getActivity(
            this, 0, Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
        val stopIntent = PendingIntent.getService(
            this, 1,
            Intent(this, ForensicMonitorService::class.java).apply { action = ACTION_STOP },
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("🛡️ VoxTrace Call Protection Active — Processing locally")
            .setContentText("കോൾ സുരക്ഷ സജീവം • Zero cloud upload")
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setContentIntent(openIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Stop", stopIntent)
            .build()
    }

    private fun teardownAndStop() {
        isRunning.set(false)
        resetCounters()
        streamManager?.stop()
        streamManager = null
        FloatingOverlayService.hide(applicationContext)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        stopSelf()
    }

    override fun onDestroy() {
        if (isRunning.get() || streamManager != null) {
            teardownAndStop()
        }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "VoxTrace Call Protection",
                NotificationManager.IMPORTANCE_LOW
            ).apply { setShowBadge(false) }
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
        }
    }
}