package com.voxtrace.app.audio

import android.content.Context
import android.media.MediaMetadataRetriever
import android.net.Uri
import android.provider.OpenableColumns
import java.io.ByteArrayOutputStream

data class MetadataScanResult(
    val hasAiProvenanceTag: Boolean,
    val isSuspiciousEncoding: Boolean,
    val matchedTags: List<String>,
    val summary: String
)

// Lightweight offline metadata & header scanner for shared audio files.
// Checks filename, MediaMetadataRetriever tags, and the first 64 KB of raw bytes
// for C2PA / SynthID / AI voice-generator markers without any network calls.
object MetadataProvenanceScanner {

    private const val HEADER_SCAN_BYTES = 65_536

    private val aiGeneratorMarkers = listOf(
        "c2pa",
        "jumb",
        "synthid",
        "elevenlabs",
        "kikivoice",
        "resemble",
        "xtts",
        "coqui",
        "playht",
        "murf",
        "voicemaker",
        "openai",
        "fishaudio",
        "bark",
        "tortoise"
    )

    private val reencodeMarkers = listOf(
        "lavf",
        "ffmpeg",
        "lame",
        "encoder"
    )

    fun scan(context: Context, uri: Uri): MetadataScanResult {
        val textPool = StringBuilder()

        // 1. Filename from ContentResolver
        try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val nameIdx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        if (nameIdx >= 0) textPool.append(' ').append(cursor.getString(nameIdx) ?: "")
                    }
                }
        } catch (_: Exception) {
            // Ignore unreadable display name
        }

        // 2. Standard audio metadata tags
        val retriever = MediaMetadataRetriever()
        try {
            retriever.setDataSource(context, uri)
            val keys = listOf(
                MediaMetadataRetriever.METADATA_KEY_ARTIST,
                MediaMetadataRetriever.METADATA_KEY_TITLE,
                MediaMetadataRetriever.METADATA_KEY_ALBUM,
                MediaMetadataRetriever.METADATA_KEY_AUTHOR,
                MediaMetadataRetriever.METADATA_KEY_WRITER,
                MediaMetadataRetriever.METADATA_KEY_COMPOSER,
                MediaMetadataRetriever.METADATA_KEY_MIMETYPE
            )
            for (k in keys) {
                val v = retriever.extractMetadata(k)
                if (!v.isNullOrBlank()) textPool.append(' ').append(v)
            }
        } catch (_: Exception) {
            // Some WhatsApp content URIs restrict metadata retrieval
        } finally {
            try { retriever.release() } catch (_: Exception) {}
        }

        // 3. First 64 KB of raw file header bytes
        try {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                val buffer = ByteArray(4096)
                val out = ByteArrayOutputStream()
                var total = 0
                while (total < HEADER_SCAN_BYTES) {
                    val read = stream.read(buffer, 0, minOf(buffer.size, HEADER_SCAN_BYTES - total))
                    if (read <= 0) break
                    out.write(buffer, 0, read)
                    total += read
                }
                val ascii = String(out.toByteArray(), Charsets.ISO_8859_1)
                // Keep only printable ASCII to catch embedded JSON/XMP/ID3/C2PA strings cleanly
                val printable = ascii.replace(Regex("[^\\x20-\\x7E]"), " ")
                textPool.append(' ').append(printable)
            }
        } catch (_: Exception) {
            // Ignore stream errors
        }

        val haystack = textPool.toString().lowercase()
        val matchedAi = aiGeneratorMarkers.filter { haystack.contains(it) }
        val matchedReencode = reencodeMarkers.filter { haystack.contains(it) }

        return when {
            matchedAi.isNotEmpty() -> MetadataScanResult(
                hasAiProvenanceTag = true,
                isSuspiciousEncoding = true,
                matchedTags = matchedAi,
                summary = "AI provenance tag found in file header/name: ${matchedAi.joinToString(", ")}"
            )
            matchedReencode.isNotEmpty() -> MetadataScanResult(
                hasAiProvenanceTag = false,
                isSuspiciousEncoding = true,
                matchedTags = matchedReencode,
                summary = "Re-encoded audio header detected (${matchedReencode.joinToString(", ")}) — check carefully."
            )
            else -> MetadataScanResult(
                hasAiProvenanceTag = false,
                isSuspiciousEncoding = false,
                matchedTags = emptyList(),
                summary = "No embedded AI provenance tags found."
            )
        }
    }
}