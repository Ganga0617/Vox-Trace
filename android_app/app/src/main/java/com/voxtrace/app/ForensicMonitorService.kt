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
    private var lastOverlayThreatState: Boolean? = null

    override fun onCreate() {
        super.onCreate()
        createNotificationChannel()
        Log.i(TAG, "Service created.")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                Log.i(TAG, "Stop action received — initiating clean teardown.")
                teardownAndStop()
                return START_NOT_STICKY
            }
            ACTION_START, null -> {
                if (isRunning.compareAndSet(false, true)) {
                    Log.i(TAG, "Starting Foreground Service + ONNX Audio Stream + Floating Overlay.")
                    promoteToForeground()
                    lastOverlayThreatState = null
                    FloatingOverlayService.showSafe(applicationContext)
                    startLiveAudioPipeline()
                } else {
                    streamManager?.activeLanguage = activeLanguage
                    Log.w(TAG, "Service already running — ignoring duplicate start signal.")
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun startLiveAudioPipeline() {
        streamManager = LiveAudioStreamManager(applicationContext).apply {
            activeLanguage = ForensicMonitorService.activeLanguage
            onScoreUpdate = { update ->
                liveListener?.invoke(update)

                // Day 22: Trigger floating overlay based on smoothed synthetic risk
                if (!update.isSilent) {
                    val isThreat = update.smoothedProbability >= FloatingOverlayService.THREAT_THRESHOLD
                    if (isThreat) {
                        lastOverlayThreatState = true
                        FloatingOverlayService.showThreat(applicationContext, update.smoothedProbability)
                    } else if (lastOverlayThreatState != false) {
                        lastOverlayThreatState = false
                        FloatingOverlayService.showSafe(applicationContext)
                    }
                }
            }
            start()
        }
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
        val openAppIntent = Intent(this, MainActivity::class.java)
        val openPendingIntent = PendingIntent.getActivity(
            this, 0, openAppIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val stopIntent = Intent(this, ForensicMonitorService::class.java).apply {
            action = ACTION_STOP
        }
        val stopPendingIntent = PendingIntent.getService(
            this, 1, stopIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle("🛡️ VoxTrace Call Protection Active — Processing locally")
            .setContentText("കോൾ സുരക്ഷ സജീവം • Zero cloud upload")
            .setStyle(
                NotificationCompat.BigTextStyle().bigText(
                    "Processing locally on your device. No voice data leaves this phone.\nകോൾ സുരക്ഷ സജീവം — ശബ്ദം ഈ ഫോണിൽ തന്നെ പരിശോധിക്കുന്നു."
                )
            )
            .setOngoing(true)
            .setPriority(NotificationCompat.PRIORITY_LOW)
            .setCategory(NotificationCompat.CATEGORY_CALL)
            .setContentIntent(openPendingIntent)
            .addAction(android.R.drawable.ic_menu_close_clear_cancel, "Stop", stopPendingIntent)
            .build()
    }

    private fun teardownAndStop() {
        isRunning.set(false)
        lastOverlayThreatState = null
        streamManager?.stop()
        streamManager = null
        FloatingOverlayService.hide(applicationContext)

        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.N) {
            stopForeground(STOP_FOREGROUND_REMOVE)
        } else {
            @Suppress("DEPRECATION")
            stopForeground(true)
        }
        Log.i(TAG, "Foreground notification & overlay removed. Calling stopSelf().")
        stopSelf()
    }

    override fun onDestroy() {
        if (isRunning.get() || streamManager != null) {
            teardownAndStop()
        }
        Log.i(TAG, "Service destroyed cleanly — zero idle battery drain.")
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun createNotificationChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val channel = NotificationChannel(
                CHANNEL_ID,
                "VoxTrace Call Protection",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Displays an active badge while VoxTrace monitors a call locally."
                setShowBadge(false)
            }
            val manager = getSystemService(NotificationManager::class.java)
            manager.createNotificationChannel(channel)
        }
    }
}