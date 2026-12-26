package com.voxtrace.app.audio

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.os.FileObserver
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.util.Log
import androidx.core.app.NotificationCompat
import com.voxtrace.app.MainActivity
import com.voxtrace.app.ml.OnnxInferenceEngine
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Automatically analyzes saved call recordings right after a call ends.
 * - Armed strictly when a real call starts (CALL_STATE_OFFHOOK).
 * - Polls both MediaStore and OEM call-recording directories at 2s, 5s, 9s, 14s
 *   after hang-up to catch recordings that flush slowly.
 * - Runs SpeakerDiarizer (Speaker A / Speaker B) with a 2.5s timeline fallback.
 * - Passes the full report to MainActivity when the notification is tapped.
 * - Zero idle battery drain once disarmed.
 */
object CallRecordingWatcher {

    private const val TAG = "VoxTrace-PostCall"
    private const val CHANNEL_ID = "voxtrace_post_call_results"
    private const val NOTIFICATION_ID = 2002
    private const val PREFS_NAME = "voxtrace_post_call_prefs"
    private const val KEY_LAST_FILE = "last_scanned_file"

    const val EXTRA_SHOW_POST_CALL_REPORT = "extra_show_post_call_report"
    const val EXTRA_POST_CALL_TITLE = "extra_post_call_title"
    const val EXTRA_POST_CALL_DETAILS = "extra_post_call_details"
    const val EXTRA_POST_CALL_IS_AI = "extra_post_call_is_ai"

    private const val WINDOW_SAMPLES = 40_000  // 2.5 s at 16 kHz
    private const val HOP_SAMPLES = 24_000     // 1.5 s step for timeline summary
    private const val MAX_WATCH_AFTER_CALL_MS = 22_000L

    private val retryDelaysMs = longArrayOf(2_000L, 5_000L, 9_000L, 14_000L)

    private val isArmed = AtomicBoolean(false)
    private val isAnalyzing = AtomicBoolean(false)
    private val hasCompletedCurrentCall = AtomicBoolean(false)

    private val mainHandler = Handler(Looper.getMainLooper())
    private val worker = Executors.newSingleThreadExecutor()

    private var fileObserver: FileObserver? = null
    private var disarmRunnable: Runnable? = null

    @Volatile
    private var callStartTimeMs = 0L

    @Volatile
    private var activeLanguage = "english"

    private val candidateFolders = listOf(
        "Recordings/Call",
        "Call",
        "Sounds/Call",
        "Recordings/Call Recordings",
        "MIUI/sound_recorder/call_rec"
    )

    fun armForCall(context: Context, language: String = "english") {
        val appCtx = context.applicationContext
        // Cancel any lingering disarm timer from a previous call
        disarmRunnable?.let { mainHandler.removeCallbacks(it) }
        disarmRunnable = null

        callStartTimeMs = System.currentTimeMillis()
        activeLanguage = language
        hasCompletedCurrentCall.set(false)
        isArmed.set(true)

        val dir = findExistingRecordingDir()
        if (dir != null) {
            startObserver(appCtx, dir)
            Log.i(TAG, "Armed for call at $callStartTimeMs | Watching: ${dir.absolutePath}")
        } else {
            Log.i(TAG, "Armed for call at $callStartTimeMs | No direct folder found — using MediaStore fallback.")
        }
    }

    fun onCallEnded(context: Context, language: String = activeLanguage) {
        val appCtx = context.applicationContext
        if (!isArmed.get() || callStartTimeMs <= 0L) {
            Log.d(TAG, "Ignoring onCallEnded — no real call was armed.")
            return
        }

        val callStartSnapshot = callStartTimeMs
        activeLanguage = language
        Log.i(TAG, "Call ended — starting automatic post-call scan retries.")

        // Retry multiple times because Samsung/OEM dialers often finish writing after 3–8 seconds
        for (delay in retryDelaysMs) {
            mainHandler.postDelayed({
                if (hasCompletedCurrentCall.get()) return@postDelayed
                worker.execute {
                    if (hasCompletedCurrentCall.get()) return@execute
                    val uri = findNewestRecording(appCtx, callStartSnapshot)
                    if (uri != null) {
                        Log.i(TAG, "Found new call recording after ${delay}ms: $uri")
                        analyzeRecordingUri(appCtx, uri, activeLanguage)
                    } else {
                        Log.d(TAG, "No new call recording found yet at +${delay}ms.")
                    }
                }
            }, delay)
        }

        // Auto-stop FileObserver after 22s so idle battery drain stays near zero
        disarmRunnable?.let { mainHandler.removeCallbacks(it) }
        val r = Runnable { disarm() }
        disarmRunnable = r
        mainHandler.postDelayed(r, MAX_WATCH_AFTER_CALL_MS)
    }

    fun disarm() {
        disarmRunnable?.let { mainHandler.removeCallbacks(it) }
        disarmRunnable = null
        try {
            fileObserver?.stopWatching()
        } catch (_: Exception) {
        }
        fileObserver = null
        isArmed.set(false)
        callStartTimeMs = 0L
        Log.i(TAG, "Post-call watcher disarmed.")
    }

    private fun findExistingRecordingDir(): File? {
        val root = Environment.getExternalStorageDirectory()
        return candidateFolders.map { File(root, it) }.firstOrNull { it.exists() && it.isDirectory }
    }

    @Suppress("DEPRECATION")
    private fun startObserver(context: Context, dir: File) {
        try {
            fileObserver?.stopWatching()
        } catch (_: Exception) {
        }
        fileObserver = object : FileObserver(dir.absolutePath, CLOSE_WRITE or MOVED_TO) {
            override fun onEvent(event: Int, path: String?) {
                if (path.isNullOrBlank() || hasCompletedCurrentCall.get()) return
                val file = File(dir, path)
                if (!file.exists() || !isSupportedAudio(file.name)) return
                mainHandler.postDelayed({
                    worker.execute {
                        if (!hasCompletedCurrentCall.get()) {
                            analyzeRecordingUri(context, Uri.fromFile(file), activeLanguage)
                        }
                    }
                }, 1200L)
            }
        }.apply { startWatching() }
    }

    private fun findNewestRecording(context: Context, sinceMs: Long): Uri? {
        // 1. Direct folder check (fastest on Samsung Recordings/Call)
        val dir = findExistingRecordingDir()
        if (dir != null) {
            val newestFile = dir.listFiles()
                ?.filter { it.isFile && isSupportedAudio(it.name) && it.lastModified() >= (sinceMs - 5_000L) }
                ?.maxByOrNull { it.lastModified() }
            if (newestFile != null) {
                return Uri.fromFile(newestFile)
            }
        }

        // 2. Fallback: MediaStore query for newly added audio files
        return findNewestRecordingViaMediaStore(context, sinceMs)
    }

    private fun isSupportedAudio(name: String): Boolean {
        val lower = name.lowercase()
        return lower.endsWith(".m4a") || lower.endsWith(".amr") ||
                lower.endsWith(".mp3") || lower.endsWith(".wav") ||
                lower.endsWith(".3gp") || lower.endsWith(".ogg")
    }

    private fun findNewestRecordingViaMediaStore(context: Context, sinceMs: Long): Uri? {
        val projection = arrayOf(
            MediaStore.Audio.Media._ID,
            MediaStore.Audio.Media.DISPLAY_NAME,
            MediaStore.Audio.Media.DATE_ADDED
        )
        val sinceSec = (sinceMs / 1000L) - 5L
        val selection = "${MediaStore.Audio.Media.DATE_ADDED} >= ?"
        val selectionArgs = arrayOf(sinceSec.toString())
        val sortOrder = "${MediaStore.Audio.Media.DATE_ADDED} DESC"

        return try {
            context.contentResolver.query(
                MediaStore.Audio.Media.EXTERNAL_CONTENT_URI,
                projection,
                selection,
                selectionArgs,
                sortOrder
            )?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val id = cursor.getLong(cursor.getColumnIndexOrThrow(MediaStore.Audio.Media._ID))
                    val name = cursor.getString(cursor.getColumnIndexOrThrow(MediaStore.Audio.Media.DISPLAY_NAME))
                    if (name != null && isSupportedAudio(name)) {
                        ContentUris.withAppendedId(MediaStore.Audio.Media.EXTERNAL_CONTENT_URI, id)
                    } else null
                } else null
            }
        } catch (e: Exception) {
            Log.w(TAG, "MediaStore query failed (check READ_MEDIA_AUDIO permission): ${e.message}")
            null
        }
    }

    private fun analyzeRecordingUri(context: Context, uri: Uri, language: String) {
        if (!isAnalyzing.compareAndSet(false, true)) return

        val key = uri.toString()
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        if (prefs.getString(KEY_LAST_FILE, null) == key) {
            isAnalyzing.set(false)
            return
        }

        var engine: OnnxInferenceEngine? = null
        try {
            val decoded = AudioDecoderHelper.decodeUriTo16kMono(context, uri)
            val extractor = FeatureExtractor(AudioDecoderHelper.TARGET_SAMPLE_RATE)
            engine = OnnxInferenceEngine(context)

            val diarized = SpeakerDiarizer.diarize(decoded.pcm16k, AudioDecoderHelper.TARGET_SAMPLE_RATE)
            val summaryLines = ArrayList<String>()
            var anyAiDetected = false

            if (diarized.numSpeakers >= 2 && diarized.tracks.size >= 2) {
                for ((speaker, pcm) in diarized.tracks) {
                    if (pcm.size < 8_000) continue
                    val feats = extractor.extract(pcm)
                    val prob = engine.predict(feats, language).syntheticProbability
                    val zone = SpeakerDiarizer.zoneOf(prob)
                    if (zone == "SYNTHETIC") anyAiDetected = true
                    val riskPct = (prob * 100).toInt()
                    summaryLines.add("$speaker: $zone ($riskPct% AI risk)")
                }
            } else {
                // Fallback: 2.5s sliding-window timeline breakdown
                var start = 0
                while (start + 8_000 <= decoded.pcm16k.size) {
                    val end = minOf(start + WINDOW_SAMPLES, decoded.pcm16k.size)
                    val slice = decoded.pcm16k.copyOfRange(start, end)
                    val feats = extractor.extract(slice)
                    val prob = engine.predict(feats, language).syntheticProbability
                    val zone = SpeakerDiarizer.zoneOf(prob)
                    if (zone == "SYNTHETIC") anyAiDetected = true
                    val t0 = start / 16_000f
                    val t1 = end / 16_000f
                    val riskPct = (prob * 100).toInt()
                    summaryLines.add("${"%.1f".format(t0)}–${"%.1f".format(t1)}s: $zone ($riskPct% AI risk)")
                    start += HOP_SAMPLES
                }
            }

            prefs.edit().putString(KEY_LAST_FILE, key).apply()
            hasCompletedCurrentCall.set(true)
            postResultNotification(context, anyAiDetected, summaryLines.joinToString("\n"))
            disarm()
        } catch (e: Exception) {
            Log.e(TAG, "Post-call analysis failed for $uri: ${e.message}", e)
        } finally {
            try {
                engine?.close()
            } catch (_: Exception) {
            }
            isAnalyzing.set(false)
        }
    }

    private fun postResultNotification(context: Context, isAiDetected: Boolean, details: String) {
        val manager = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                CHANNEL_ID,
                "VoxTrace Post-Call Scan",
                NotificationManager.IMPORTANCE_HIGH
            )
            manager.createNotificationChannel(ch)
        }

        val title = if (isAiDetected) {
            "🚨 AI Voice Detected in Last Call / അവസാന കോളിൽ AI ശബ്ദം കണ്ടെത്തി"
        } else {
            "🟢 Last Call Analyzed / അവസാന കോൾ പരിശോധിച്ചു"
        }

        val openAppIntent = Intent(context, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_NEW_TASK or
                    Intent.FLAG_ACTIVITY_CLEAR_TOP or
                    Intent.FLAG_ACTIVITY_SINGLE_TOP
            putExtra(EXTRA_SHOW_POST_CALL_REPORT, true)
            putExtra(EXTRA_POST_CALL_TITLE, title)
            putExtra(EXTRA_POST_CALL_DETAILS, details)
            putExtra(EXTRA_POST_CALL_IS_AI, isAiDetected)
        }
        val openPendingIntent = PendingIntent.getActivity(
            context,
            NOTIFICATION_ID,
            openAppIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val notification = NotificationCompat.Builder(context, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_lock_idle_lock)
            .setContentTitle(title)
            .setContentText(details.replace("\n", " • "))
            .setStyle(NotificationCompat.BigTextStyle().bigText(details))
            .setContentIntent(openPendingIntent)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .setAutoCancel(false)
            .build()

        manager.notify(NOTIFICATION_ID, notification)
    }
}