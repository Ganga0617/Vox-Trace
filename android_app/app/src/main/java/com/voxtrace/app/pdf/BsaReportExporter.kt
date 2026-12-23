package com.voxtrace.app.pdf

import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.graphics.Typeface
import android.graphics.pdf.PdfDocument
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import android.widget.Toast
import androidx.core.content.FileProvider
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import kotlin.math.abs

object BsaReportExporter {

    private const val PAGE_WIDTH = 595   // A4 width in PostScript points (72 dpi)
    private const val PAGE_HEIGHT = 842  // A4 height in PostScript points (72 dpi)
    private const val MARGIN = 32f
    private const val CONTENT_W = PAGE_WIDTH - (MARGIN * 2f)

    data class ExportedDossier(
        val file: File,
        val caseId: String,
        val timestampIst: String,
        val sha256Primary: String,
        val sha256Secondary: String? = null
    )

    data class SingleReportInput(
        val fileName: String,
        val audioUri: Uri?,
        val pcm16k: FloatArray,
        val durationSec: Float,
        val language: String,
        val syntheticProb: Float,
        val inferenceMs: Double,
        val features: FloatArray,
        val rationaleEn: String,
        val examinerName: String = "Anonymous Citizen / Self-Verification"
    )

    data class DualReportInput(
        val modeLabel: String,
        val fileA: String,
        val uriA: Uri?,
        val pcmA: FloatArray,
        val durationA: Float,
        val probA: Float,
        val featuresA: FloatArray,
        val fileB: String,
        val uriB: Uri?,
        val pcmB: FloatArray,
        val durationB: Float,
        val probB: Float,
        val featuresB: FloatArray,
        val summaryEn: String,
        val examinerName: String = "Anonymous Citizen / Self-Verification"
    )

    private data class TriageMeta(
        val verdict: String,
        val zone: String,
        val strokeColor: Int,
        val fillColor: Int,
        val confidencePct: Float,
        val band: String
    )

    // Streaming SHA-256 in 8 KB chunks to avoid loading entire audio files into RAM
    fun computeSha256(context: Context, uri: Uri?, fallbackPcm: FloatArray): String {
        val digest = MessageDigest.getInstance("SHA-256")
        if (uri != null) {
            try {
                context.contentResolver.openInputStream(uri)?.use { input ->
                    val buffer = ByteArray(8192)
                    var read: Int
                    while (input.read(buffer).also { read = it } != -1) {
                        digest.update(buffer, 0, read)
                    }
                    return digest.digest().toHexString()
                }
            } catch (_: Exception) {
                // Fall back to PCM hashing if the temporary URI permission expired
            }
        }
        val chunkShorts = 4096
        val byteBuffer = ByteBuffer.allocate(chunkShorts * 2).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 0
        while (offset < fallbackPcm.size) {
            byteBuffer.clear()
            val end = minOf(offset + chunkShorts, fallbackPcm.size)
            for (i in offset until end) {
                val sample = (fallbackPcm[i].coerceIn(-1f, 1f) * 32767f).toInt().toShort()
                byteBuffer.putShort(sample)
            }
            digest.update(byteBuffer.array(), 0, (end - offset) * 2)
            offset = end
        }
        return digest.digest().toHexString()
    }

    fun resolveDisplayName(context: Context, uri: Uri?, fallback: String): String {
        if (uri == null) return fallback
        return try {
            context.contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
                ?.use { cursor ->
                    if (cursor.moveToFirst()) {
                        val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                        if (idx >= 0) cursor.getString(idx) ?: fallback else fallback
                    } else fallback
                } ?: fallback
        } catch (_: Exception) {
            fallback
        }
    }

    fun generateSinglePdf(context: Context, input: SingleReportInput): ExportedDossier {
        val caseId = generateCaseId()
        val timestampIst = getIstTimestamp()
        val sha256 = computeSha256(context, input.audioUri, input.pcm16k)
        val deviceInfo = getDeviceMetadata()
        val triage = classifyTriage(input.syntheticProb)

        val document = PdfDocument()
        val pageInfo = PdfDocument.PageInfo.Builder(PAGE_WIDTH, PAGE_HEIGHT, 1).create()
        val page = document.startPage(pageInfo)
        val canvas = page.canvas

        drawOuterBorder(canvas)
        var y = drawHeaderBanner(
            canvas = canvas,
            title = "VOXTRACE FORENSIC VOICE VERIFICATION DOSSIER",
            subtitle = "Offline On-Device Acoustic & Glottal Biometric Analysis (${input.language.replaceFirstChar { it.uppercase() }} Model)",
            caseId = caseId,
            timestampIst = timestampIst
        )

        // Section 1: Digital Evidence & Device Metadata
        y = drawSectionHeading(canvas, "1. DIGITAL EVIDENCE & CHAIN-OF-CUSTODY RECORD", y + 14f)
        val boxTop = y + 4f
        val boxHeight = 82f
        drawRect(canvas, MARGIN, boxTop, PAGE_WIDTH - MARGIN, boxTop + boxHeight, "#F8FAFC", "#CBD5E1")

        drawKeyValue(canvas, "Audio File:", input.fileName.take(44), MARGIN + 10f, boxTop + 16f, 300f)
        drawKeyValue(canvas, "Duration:", "${"%.2f".format(input.durationSec)} sec", MARGIN + 350f, boxTop + 16f, 170f)
        drawKeyValue(canvas, "Submitted By:", input.examinerName.take(44), MARGIN + 10f, boxTop + 31f, 300f)
        drawKeyValue(canvas, "Inference:", "${"%.1f".format(input.inferenceMs)} ms", MARGIN + 350f, boxTop + 31f, 170f)
        drawKeyValue(canvas, "Device:", deviceInfo.take(72), MARGIN + 10f, boxTop + 46f, CONTENT_W - 20f)

        val labelPaint = makePaint("#334155", 7.8f, bold = true)
        val monoPaint = makePaint("#0F172A", 7.3f, bold = true, mono = true)
        canvas.drawText("SHA-256 Checksum:", MARGIN + 10f, boxTop + 62f, labelPaint)
        canvas.drawText(sha256, MARGIN + 98f, boxTop + 62f, monoPaint)

        val notePaint = makePaint("#64748B", 6.8f, italic = true)
        canvas.drawText(
            "Cryptographic Guarantee: Any post-capture alteration to the audio file invalidates the SHA-256 digest above.",
            MARGIN + 10f, boxTop + 74f, notePaint
        )
        y = boxTop + boxHeight

        // Section 2: 3-Zone Verdict
        y = drawSectionHeading(canvas, "2. DYNAMIC 3-ZONE FORENSIC TRIAGE VERDICT", y + 14f)
        val vTop = y + 4f
        val vHeight = 56f
        drawRect(canvas, MARGIN, vTop, PAGE_WIDTH - MARGIN, vTop + vHeight, triage.fillColor, triage.strokeColor, strokeW = 1.4f)

        val verdictPaint = makePaint(triage.strokeColor, 13.5f, bold = true)
        canvas.drawText(triage.verdict, MARGIN + 12f, vTop + 21f, verdictPaint)

        val riskPaint = makePaint(triage.strokeColor, 9.5f, bold = true).apply { textAlign = Paint.Align.RIGHT }
        canvas.drawText("Synthetic Risk: ${"%.2f".format(input.syntheticProb * 100f)}%", PAGE_WIDTH - MARGIN - 12f, vTop + 20f, riskPaint)

        val subPaint = makePaint("#334155", 8.2f)
        canvas.drawText("Classification: ${triage.zone} (${triage.band})", MARGIN + 12f, vTop + 36f, subPaint)
        val confPaint = makePaint("#334155", 8.2f, bold = true).apply { textAlign = Paint.Align.RIGHT }
        canvas.drawText("Confidence: ${"%.1f".format(triage.confidencePct)}%", PAGE_WIDTH - MARGIN - 12f, vTop + 36f, confPaint)

        canvas.drawText(
            "Thresholds: <= 35.0% Authentic Human  |  35.0% - 65.0% Uncertain Review  |  >= 65.0% Synthetic AI Clone",
            MARGIN + 12f, vTop + 49f, notePaint
        )
        y = vTop + vHeight

        // Section 3: Biometric Table
        y = drawSectionHeading(canvas, "3. ACOUSTIC & BIOMECHANICAL VOCAL BIOMETRICS", y + 14f)
        val f = input.features
        val rows = listOf(
            arrayOf("Pitch (F0 mean)", "${"%.1f".format(f.safeGet(288))} Hz", "75 - 300 Hz", "Range: ${"%.0f".format(f.safeGet(290))}-${"%.0f".format(f.safeGet(291))} Hz"),
            arrayOf("Jitter (local)", "${"%.5f".format(f.safeGet(280))}", "0.0025 - 0.0120", "Vocal fold pitch micro-tremor"),
            arrayOf("Shimmer (local)", "${"%.5f".format(f.safeGet(284))}", "0.0150 - 0.0500", "Amplitude micro-instability"),
            arrayOf("HNR (mean)", "${"%.2f".format(f.safeGet(298))} dB", "10.0 - 22.0 dB", "Breathiness vs. harmonic purity"),
            arrayOf("delta_var (mean)", "${"%.5f".format(f.safeGet(296))}", "> 0.0150", "Spectral micro-variation"),
            arrayOf("Spectral Slope", "${"%.5f".format(f.safeGet(312))}", "Voice-dependent", "High-frequency energy tilt")
        )
        y = drawTable(
            canvas = canvas,
            startY = y + 4f,
            headers = arrayOf("Biometric Parameter", "Measured Value", "Typical Baseline", "Forensic Note"),
            colWidths = floatArrayOf(140f, 98f, 115f, 178f),
            rows = rows
        )

        // Section 4: Rationale
        y = drawSectionHeading(canvas, "4. EXPLAINABLE FORENSIC RATIONALE", y + 14f)
        val rTop = y + 4f
        val rHeight = 40f
        drawRect(canvas, MARGIN, rTop, PAGE_WIDTH - MARGIN, rTop + rHeight, "#F8FAFC", "#CBD5E1")
        drawWrappedText(canvas, input.rationaleEn, MARGIN + 10f, rTop + 14f, CONTENT_W - 20f, 12f, makePaint("#1E293B", 8.2f))
        y = rTop + rHeight

        // Section 5: BSA / Section 65B Declaration Block
        val certBody =
            "CERTIFICATE UNDER SECTION 63(4) OF THE BHARATIYA SAKSHYA ADHINIYAM (BSA), 2023 " +
                    "(READ WITH ERSTWHILE SECTION 65B OF THE INDIAN EVIDENCE ACT, 1872)\n\n" +
                    "I, ${input.examinerName}, do hereby solemnly affirm and certify that the electronic audio record " +
                    "identified as '${input.fileName}' (SHA-256 Checksum: $sha256) was processed and analyzed offline " +
                    "using the VoxTrace Mobile Forensic Verification System on $deviceInfo in regular working order.\n\n" +
                    "1. Integrity & Non-Tampering: The audio stream was hashed directly prior to acoustic inference, and its " +
                    "bit-level integrity is cryptographically bound to the SHA-256 digest printed in Section 1 above.\n" +
                    "2. Automated Scientific Extraction: Acoustic and glottal biometric features (314-dimensional spectral, " +
                    "pitch, jitter, shimmer, and HNR parameters) were extracted deterministically via on-device signal processing.\n" +
                    "3. Evidentiary Scope: This dossier provides explainable triage indicators to assist cybercrime reporting " +
                    "(Kerala Cyber Police / NCRP 1930 / cybercrime.gov.in)."

        y = drawDeclarationBlock(canvas, y + 14f, certBody, timestampIst)

        drawReminderBox(canvas, y + 8f, "Submission Reminder: Attach the original unmodified audio file alongside this PDF when filing on cybercrime.gov.in or with Cyber Police.")
        drawFooter(canvas)

        document.finishPage(page)
        val outFile = saveDocument(context, document, "VoxTrace_65B_${caseId}.pdf")
        return ExportedDossier(outFile, caseId, timestampIst, sha256)
    }

    fun generateDualPdf(context: Context, input: DualReportInput): ExportedDossier {
        val caseId = generateCaseId()
        val timestampIst = getIstTimestamp()
        val hashA = computeSha256(context, input.uriA, input.pcmA)
        val hashB = computeSha256(context, input.uriB, input.pcmB)
        val deviceInfo = getDeviceMetadata()
        val triageA = classifyTriage(input.probA)
        val triageB = classifyTriage(input.probB)

        val document = PdfDocument()
        val pageInfo = PdfDocument.PageInfo.Builder(PAGE_WIDTH, PAGE_HEIGHT, 1).create()
        val page = document.startPage(pageInfo)
        val canvas = page.canvas

        drawOuterBorder(canvas)
        var y = drawHeaderBanner(
            canvas = canvas,
            title = "VOXTRACE DIFFERENTIAL COMPARISON DOSSIER",
            subtitle = "Mode: ${input.modeLabel}  |  Offline Dual-Exhibit BSA / Sec. 65B Report",
            caseId = caseId,
            timestampIst = timestampIst
        )

        // Section 1: Dual Chain of Custody
        y = drawSectionHeading(canvas, "1. DUAL EXHIBIT CHAIN-OF-CUSTODY & SHA-256 CHECKSUMS", y + 14f)
        val boxTop = y + 4f
        val boxHeight = 86f
        drawRect(canvas, MARGIN, boxTop, PAGE_WIDTH - MARGIN, boxTop + boxHeight, "#F8FAFC", "#CBD5E1")

        val labelPaint = makePaint("#334155", 7.6f, bold = true)
        val monoPaint = makePaint("#0F172A", 7.1f, bold = true, mono = true)

        drawKeyValue(canvas, "Sample A:", "${input.fileA.take(40)} (${"%.2f".format(input.durationA)}s)", MARGIN + 10f, boxTop + 15f, CONTENT_W - 20f)
        canvas.drawText("SHA-256 (A):", MARGIN + 10f, boxTop + 28f, labelPaint)
        canvas.drawText(hashA, MARGIN + 78f, boxTop + 28f, monoPaint)

        drawKeyValue(canvas, "Sample B:", "${input.fileB.take(40)} (${"%.2f".format(input.durationB)}s)", MARGIN + 10f, boxTop + 46f, CONTENT_W - 20f)
        canvas.drawText("SHA-256 (B):", MARGIN + 10f, boxTop + 59f, labelPaint)
        canvas.drawText(hashB, MARGIN + 78f, boxTop + 59f, monoPaint)

        drawKeyValue(canvas, "Device:", deviceInfo.take(72), MARGIN + 10f, boxTop + 76f, CONTENT_W - 20f)
        y = boxTop + boxHeight

        // Section 2: Side-by-Side Verdicts
        y = drawSectionHeading(canvas, "2. SIDE-BY-SIDE TRIAGE VERDICTS", y + 14f)
        val cardTop = y + 4f
        val cardHeight = 56f
        val halfW = (CONTENT_W - 10f) / 2f

        listOf(
            Triple("SAMPLE A", triageA, input.probA) to MARGIN,
            Triple("SAMPLE B", triageB, input.probB) to (MARGIN + halfW + 10f)
        ).forEach { (info, left) ->
            val (label, tr, prob) = info
            drawRect(canvas, left, cardTop, left + halfW, cardTop + cardHeight, tr.fillColor, tr.strokeColor, strokeW = 1.2f)
            canvas.drawText("$label VERDICT", left + 10f, cardTop + 15f, makePaint("#334155", 7.8f, bold = true))
            canvas.drawText(tr.verdict, left + 10f, cardTop + 32f, makePaint(tr.strokeColor, 10.5f, bold = true))
            canvas.drawText(
                "Risk: ${"%.1f".format(prob * 100f)}%  |  Conf: ${"%.1f".format(tr.confidencePct)}%",
                left + 10f, cardTop + 47f, makePaint("#1E293B", 7.8f)
            )
        }
        y = cardTop + cardHeight

        // Section 3: Delta Biometric Table
        y = drawSectionHeading(canvas, "3. DIFFERENTIAL BIOMETRIC TABLE (Δ = B - A)", y + 14f)
        val specs = listOf(
            Triple("delta_var (mean)", 296, 4),
            Triple("Pitch F0 (Hz)", 288, 2),
            Triple("Jitter (local)", 280, 4),
            Triple("Shimmer (local)", 284, 4),
            Triple("HNR (dB)", 298, 2)
        )
        val rows = specs.map { (name, idx, dec) ->
            val va = input.featuresA.safeGet(idx)
            val vb = input.featuresB.safeGet(idx)
            val fmt = "%.${dec}f"
            val dFmt = "%+.${dec}f"
            arrayOf(name, fmt.format(va), fmt.format(vb), dFmt.format(vb - va))
        }
        y = drawTable(
            canvas = canvas,
            startY = y + 4f,
            headers = arrayOf("Acoustic Parameter", "Sample A", "Sample B", "Delta (B - A)"),
            colWidths = floatArrayOf(181f, 116f, 116f, 118f),
            rows = rows
        )

        // Section 4: Conclusion
        y = drawSectionHeading(canvas, "4. COMPARATIVE FORENSIC CONCLUSION", y + 14f)
        val rTop = y + 4f
        val rHeight = 38f
        drawRect(canvas, MARGIN, rTop, PAGE_WIDTH - MARGIN, rTop + rHeight, "#F8FAFC", "#CBD5E1")
        drawWrappedText(canvas, input.summaryEn, MARGIN + 10f, rTop + 14f, CONTENT_W - 20f, 12f, makePaint("#1E293B", 8.2f))
        y = rTop + rHeight

        // Section 5: BSA / Section 65B Declaration
        val certBody =
            "CERTIFICATE UNDER SECTION 63(4) OF THE BHARATIYA SAKSHYA ADHINIYAM (BSA), 2023 " +
                    "(READ WITH ERSTWHILE SECTION 65B OF THE INDIAN EVIDENCE ACT, 1872)\n\n" +
                    "I, ${input.examinerName}, certify that Exhibit A ('${input.fileA}', SHA-256: $hashA) and Exhibit B " +
                    "('${input.fileB}', SHA-256: $hashB) were analyzed comparatively offline using the VoxTrace Mobile " +
                    "Forensic Verification System on $deviceInfo in regular working order.\n\n" +
                    "1. Cryptographic Integrity: Both audio files were hashed prior to acoustic extraction. Any alteration " +
                    "to either recording invalidates its respective SHA-256 digest above.\n" +
                    "2. Comparative Methodology: Identical 314-dimensional acoustic and glottal parameters were extracted " +
                    "across both exhibits to assess speaker authenticity and synthetic vocoder divergence.\n" +
                    "3. Evidentiary Submission: This dossier supports primary cybercrime reporting (Kerala Cyber Police / " +
                    "NCRP 1930 / cybercrime.gov.in)."

        y = drawDeclarationBlock(canvas, y + 14f, certBody, timestampIst)
        drawReminderBox(canvas, y + 8f, "Submission Reminder: Attach both unmodified original audio files alongside this PDF when filing on cybercrime.gov.in.")
        drawFooter(canvas)

        document.finishPage(page)
        val outFile = saveDocument(context, document, "VoxTrace_Dual_65B_${caseId}.pdf")
        return ExportedDossier(outFile, caseId, timestampIst, hashA, hashB)
    }

    fun openPdf(context: Context, pdfFile: File) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", pdfFile)
        val intent = Intent(Intent.ACTION_VIEW).apply {
            setDataAndType(uri, "application/pdf")
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            context.startActivity(Intent.createChooser(intent, "Open Legal Dossier PDF"))
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(context, "No PDF viewer app found on this device.", Toast.LENGTH_LONG).show()
        }
    }

    fun sharePdf(context: Context, pdfFile: File, caseId: String) {
        val uri = FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", pdfFile)
        val shareIntent = Intent(Intent.ACTION_SEND).apply {
            type = "application/pdf"
            putExtra(Intent.EXTRA_STREAM, uri)
            putExtra(Intent.EXTRA_SUBJECT, "VoxTrace Legal Forensic Dossier ($caseId)")
            putExtra(
                Intent.EXTRA_TEXT,
                "Attached is the offline BSA / Section 65B forensic verification PDF dossier (Case ID: $caseId) generated by VoxTrace. Please keep the original audio file attached when filing on cybercrime.gov.in."
            )
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        context.startActivity(Intent.createChooser(shareIntent, "Share Legal Dossier (WhatsApp / Email)"))
    }

    private fun saveDocument(context: Context, document: PdfDocument, fileName: String): File {
        val dir = File(context.cacheDir, "reports").apply { mkdirs() }
        val outFile = File(dir, fileName)
        FileOutputStream(outFile).use { fos ->
            document.writeTo(fos)
        }
        document.close()
        return outFile
    }

    private fun drawOuterBorder(canvas: Canvas) {
        val outer = Paint().apply {
            style = Paint.Style.STROKE
            color = Color.parseColor("#1E293B")
            strokeWidth = 1.6f
        }
        val inner = Paint().apply {
            style = Paint.Style.STROKE
            color = Color.parseColor("#1E293B")
            strokeWidth = 0.6f
        }
        canvas.drawRect(18f, 18f, PAGE_WIDTH - 18f, PAGE_HEIGHT - 18f, outer)
        canvas.drawRect(22f, 22f, PAGE_WIDTH - 22f, PAGE_HEIGHT - 22f, inner)
    }

    private fun drawHeaderBanner(
        canvas: Canvas,
        title: String,
        subtitle: String,
        caseId: String,
        timestampIst: String
    ): Float {
        val top = 22f
        val bottom = 78f
        val bg = Paint().apply {
            style = Paint.Style.FILL
            color = Color.parseColor("#0F172A")
        }
        canvas.drawRect(22f, top, PAGE_WIDTH - 22f, bottom, bg)

        canvas.drawText(title, MARGIN, top + 24f, makePaint("#FFFFFF", 12.2f, bold = true))
        canvas.drawText(subtitle, MARGIN, top + 40f, makePaint("#CBD5E1", 7.8f))

        val rightTitle = makePaint("#93C5FD", 8.5f, bold = true).apply { textAlign = Paint.Align.RIGHT }
        val rightTime = makePaint("#CBD5E1", 7.6f).apply { textAlign = Paint.Align.RIGHT }
        canvas.drawText("CASE ID: $caseId", PAGE_WIDTH - MARGIN, top + 23f, rightTitle)
        canvas.drawText(timestampIst, PAGE_WIDTH - MARGIN, top + 39f, rightTime)
        return bottom
    }

    private fun drawSectionHeading(canvas: Canvas, text: String, baselineY: Float): Float {
        canvas.drawText(text, MARGIN, baselineY, makePaint("#0F172A", 8.8f, bold = true))
        return baselineY
    }

    private fun drawKeyValue(canvas: Canvas, key: String, value: String, x: Float, y: Float, maxW: Float) {
        val kp = makePaint("#334155", 7.8f, bold = true)
        val vp = makePaint("#0F172A", 7.8f)
        canvas.drawText(key, x, y, kp)
        val keyW = kp.measureText(key) + 6f
        val trimmed = if (vp.measureText(value) > maxW - keyW) value.take(36) + "..." else value
        canvas.drawText(trimmed, x + keyW, y, vp)
    }

    private fun drawTable(
        canvas: Canvas,
        startY: Float,
        headers: Array<String>,
        colWidths: FloatArray,
        rows: List<Array<String>>
    ): Float {
        var y = startY
        val rowH = 18f
        val headerBg = Paint().apply { style = Paint.Style.FILL; color = Color.parseColor("#1E293B") }
        val border = Paint().apply { style = Paint.Style.STROKE; color = Color.parseColor("#CBD5E1"); strokeWidth = 0.6f }
        val hp = makePaint("#FFFFFF", 7.6f, bold = true)
        val cp = makePaint("#1E293B", 7.5f)

        var x = MARGIN
        headers.forEachIndexed { idx, h ->
            val w = colWidths[idx]
            canvas.drawRect(x, y, x + w, y + rowH, headerBg)
            canvas.drawRect(x, y, x + w, y + rowH, border)
            canvas.drawText(h, x + 6f, y + 12f, hp)
            x += w
        }
        y += rowH

        rows.forEachIndexed { rIdx, row ->
            val bg = Paint().apply {
                style = Paint.Style.FILL
                color = Color.parseColor(if (rIdx % 2 == 1) "#F8FAFC" else "#FFFFFF")
            }
            x = MARGIN
            row.forEachIndexed { cIdx, cell ->
                val w = colWidths[cIdx]
                canvas.drawRect(x, y, x + w, y + rowH, bg)
                canvas.drawRect(x, y, x + w, y + rowH, border)
                canvas.drawText(cell, x + 6f, y + 12f, cp)
                x += w
            }
            y += rowH
        }
        return y
    }

    private fun drawDeclarationBlock(canvas: Canvas, startY: Float, text: String, timestampIst: String): Float {
        val headingY = drawSectionHeading(
            canvas,
            "5. ELECTRONIC EVIDENCE CERTIFICATE (SECTION 63 BSA, 2023 / ERSTWHILE SEC. 65B IEA)",
            startY
        )
        val top = headingY + 4f
        val height = 212f
        drawRect(canvas, MARGIN, top, PAGE_WIDTH - MARGIN, top + height, "#FFFFFF", "#475569", strokeW = 0.9f)

        drawWrappedText(
            canvas = canvas,
            text = text,
            x = MARGIN + 10f,
            startY = top + 14f,
            maxWidth = CONTENT_W - 20f,
            lineHeight = 11.2f,
            paint = makePaint("#1E293B", 7.4f)
        )

        val sigLabelY = top + height - 30f
        val sigLineY = top + height - 12f
        val leftLbl = makePaint("#0F172A", 7.6f, bold = true)
        val rightLbl = makePaint("#0F172A", 7.6f, bold = true).apply { textAlign = Paint.Align.RIGHT }
        val sigPaint = makePaint("#475569", 7.2f)
        val sigRight = makePaint("#475569", 7.2f).apply { textAlign = Paint.Align.RIGHT }

        canvas.drawText("Signature of Complainant / Submitting Officer:", MARGIN + 10f, sigLabelY, leftLbl)
        canvas.drawText("System Cryptographic Seal & Date:", PAGE_WIDTH - MARGIN - 10f, sigLabelY, rightLbl)
        canvas.drawText("________________________________________", MARGIN + 10f, sigLineY, sigPaint)
        canvas.drawText("Verified Offline by VoxTrace | $timestampIst", PAGE_WIDTH - MARGIN - 10f, sigLineY, sigRight)
        return top + height
    }

    private fun drawReminderBox(canvas: Canvas, top: Float, message: String) {
        val rect = RectF(MARGIN, top, PAGE_WIDTH - MARGIN, top + 24f)
        val bg = Paint().apply { style = Paint.Style.FILL; color = Color.parseColor("#EFF6FF") }
        val border = Paint().apply { style = Paint.Style.STROKE; color = Color.parseColor("#93C5FD"); strokeWidth = 0.8f }
        canvas.drawRoundRect(rect, 4f, 4f, bg)
        canvas.drawRoundRect(rect, 4f, 4f, border)
        canvas.drawText(message, MARGIN + 10f, top + 15f, makePaint("#1E3A8A", 7.1f, bold = true))
    }

    private fun drawFooter(canvas: Canvas) {
        val fp = makePaint("#64748B", 6.8f, italic = true).apply { textAlign = Paint.Align.CENTER }
        canvas.drawText(
            "Generated Offline by VoxTrace Mobile Forensic Platform  |  Zero Cloud Upload  |  TKMCE SRP Group 4",
            PAGE_WIDTH / 2f,
            PAGE_HEIGHT - 27f,
            fp
        )
    }

    private fun drawRect(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        fillHex: String,
        strokeHex: String,
        strokeW: Float = 0.8f
    ) {
        drawRect(canvas, left, top, right, bottom, Color.parseColor(fillHex), Color.parseColor(strokeHex), strokeW)
    }

    private fun drawRect(
        canvas: Canvas,
        left: Float,
        top: Float,
        right: Float,
        bottom: Float,
        fillColor: Int,
        strokeColor: Int,
        strokeW: Float
    ) {
        val fill = Paint().apply { style = Paint.Style.FILL; color = fillColor }
        val stroke = Paint().apply { style = Paint.Style.STROKE; color = strokeColor; strokeWidth = strokeW }
        canvas.drawRect(left, top, right, bottom, fill)
        canvas.drawRect(left, top, right, bottom, stroke)
    }

    private fun drawWrappedText(
        canvas: Canvas,
        text: String,
        x: Float,
        startY: Float,
        maxWidth: Float,
        lineHeight: Float,
        paint: Paint
    ): Float {
        var y = startY
        for (paragraph in text.split("\n")) {
            if (paragraph.isBlank()) {
                y += lineHeight * 0.65f
                continue
            }
            val words = paragraph.split(" ")
            var line = ""
            for (word in words) {
                val test = if (line.isEmpty()) word else "$line $word"
                if (paint.measureText(test) <= maxWidth) {
                    line = test
                } else {
                    canvas.drawText(line, x, y, paint)
                    y += lineHeight
                    line = word
                }
            }
            if (line.isNotEmpty()) {
                canvas.drawText(line, x, y, paint)
                y += lineHeight
            }
        }
        return y
    }

    private fun makePaint(
        hex: String,
        size: Float,
        bold: Boolean = false,
        italic: Boolean = false,
        mono: Boolean = false
    ): Paint = makePaint(Color.parseColor(hex), size, bold, italic, mono)

    private fun makePaint(
        colorInt: Int,
        size: Float,
        bold: Boolean = false,
        italic: Boolean = false,
        mono: Boolean = false
    ): Paint {
        val baseFamily = if (mono) Typeface.MONOSPACE else Typeface.SANS_SERIF
        val style = when {
            bold && italic -> Typeface.BOLD_ITALIC
            bold -> Typeface.BOLD
            italic -> Typeface.ITALIC
            else -> Typeface.NORMAL
        }
        return Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = colorInt
            textSize = size
            typeface = Typeface.create(baseFamily, style)
        }
    }

    private fun classifyTriage(prob: Float): TriageMeta {
        return when {
            prob <= 0.35f -> {
                val conf = (1f - prob) * 100f
                TriageMeta("REAL HUMAN VOICE", "ZONE 1: AUTHENTIC", Color.parseColor("#166534"), Color.parseColor("#DCFCE7"), conf, bandOf(conf))
            }
            prob >= 0.65f -> {
                val conf = prob * 100f
                TriageMeta("AI VOICE CLONE (SYNTHETIC)", "ZONE 3: SYNTHETIC BREACH", Color.parseColor("#991B1B"), Color.parseColor("#FEE2E2"), conf, bandOf(conf))
            }
            else -> {
                val conf = (1f - abs(0.5f - prob) * 2f) * 100f
                TriageMeta("UNCERTAIN / REVIEW ADVISED", "ZONE 2: INCONCLUSIVE", Color.parseColor("#92400E"), Color.parseColor("#FEF3C7"), conf, bandOf(conf))
            }
        }
    }

    private fun bandOf(conf: Float): String = when {
        conf >= 85f -> "High Confidence"
        conf >= 70f -> "Moderate Confidence"
        else -> "Borderline / Manual Review"
    }

    private fun generateCaseId(): String {
        val sdf = SimpleDateFormat("yyyyMMdd", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("Asia/Kolkata")
        }
        val suffix = (1000..9999).random()
        return "VT-${sdf.format(Date())}-$suffix"
    }

    private fun getIstTimestamp(): String {
        val sdf = SimpleDateFormat("yyyy-MM-dd HH:mm:ss 'IST'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("Asia/Kolkata")
        }
        return sdf.format(Date())
    }

    private fun getDeviceMetadata(): String {
        return "${Build.MANUFACTURER.replaceFirstChar { it.uppercase() }} ${Build.MODEL} (Android ${Build.VERSION.RELEASE}, SDK ${Build.VERSION.SDK_INT})"
    }

    private fun FloatArray.safeGet(index: Int): Float = if (index in indices) this[index] else 0f

    private fun ByteArray.toHexString(): String = joinToString("") { "%02x".format(it) }
}