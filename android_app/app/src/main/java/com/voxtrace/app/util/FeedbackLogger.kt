package com.voxtrace.app.util

import android.content.ClipData
import android.content.Context
import android.content.Intent
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

object FeedbackLogger {

    private const val FILE_NAME = "voxtrace_pilot_feedback.csv"
    private const val HEADER =
        "timestamp,age_group,language,ear_guess,voxtrace_verdict,changed_judgment,ease_rating_1_to_5,note\n"

    fun logEntry(
        context: Context,
        ageGroup: String,
        language: String,
        earGuess: String,
        voxtraceVerdict: String,
        changedJudgment: Boolean,
        easeRating: Int,
        note: String
    ): File {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        val file = File(dir, FILE_NAME)
        if (!file.exists()) {
            file.writeText(HEADER)
        }
        val ts = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
        val safeNote = note.replace(",", ";").replace("\n", " ").trim()
        val row = "$ts,$ageGroup,$language,$earGuess,$voxtraceVerdict," +
                "${if (changedJudgment) "Yes" else "No"},${easeRating.coerceIn(1, 5)},\"$safeNote\"\n"
        file.appendText(row)
        return file
    }

    fun getEntryCount(context: Context): Int {
        val dir = context.getExternalFilesDir(null) ?: context.filesDir
        val file = File(dir, FILE_NAME)
        if (!file.exists()) return 0
        return (file.readLines().size - 1).coerceAtLeast(0)
    }

    fun shareFeedbackCsv(context: Context) {
        try {
            val dir = context.getExternalFilesDir(null) ?: context.filesDir
            val file = File(dir, FILE_NAME)
            if (!file.exists()) {
                Toast.makeText(context, "CSV file not found yet. Save feedback first.", Toast.LENGTH_SHORT).show()
                return
            }

            val uri = FileProvider.getUriForFile(
                context,
                "${context.packageName}.fileprovider",
                file
            )

            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = "text/csv"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "VoxTrace Pilot Feedback Evidence")
                clipData = ClipData.newRawUri("VoxTrace Feedback CSV", uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }

            val chooser = Intent.createChooser(shareIntent, "Export Pilot Feedback CSV")
            chooser.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            context.startActivity(chooser)
        } catch (e: Exception) {
            Toast.makeText(
                context,
                "Export failed: ${e.message}",
                Toast.LENGTH_LONG
            ).show()
        }
    }
}