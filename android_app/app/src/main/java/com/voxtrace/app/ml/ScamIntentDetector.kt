package com.voxtrace.app.ml

import kotlin.math.max
import kotlin.math.min

data class ScamIntentResult(
    val pSynth: Float,
    val pIntent: Float,
    val riskFinal: Float,
    val borderlineAcoustic: Boolean,
    val escalatedToThreat: Boolean,
    val finalVerdict: String,
    val matchedKeywords: List<String>,
    val warningEn: String,
    val warningMl: String
)

// Offline port of VoxTrace Day 18 src/ml/intent_detector.py.
// Scans English and transliterated Malayalam transcripts/messages for extortion,
// digital arrest, phishing, and emergency-impersonation triggers.
object ScamIntentDetector {

    const val BORDERLINE_LOW = 0.35f
    const val BORDERLINE_HIGH = 0.65f
    private const val FUZZY_THRESHOLD = 0.84f

    private val scamKeywordWeights: Map<String, Float> = mapOf(
        // High-Severity Extortion & Digital Arrest (English)
        "digital arrest" to 0.95f,
        "arrest warrant" to 0.90f,
        "police custody" to 0.90f,
        "cbi" to 0.85f,
        "cyber crime" to 0.85f,
        "cyber police" to 0.85f,
        "narcotics" to 0.85f,
        "customs" to 0.70f,
        "money laundering" to 0.90f,
        "supreme court" to 0.75f,
        "video call investigation" to 0.90f,
        "do not hang up" to 0.80f,
        "urgent transfer" to 0.85f,
        "safe account" to 0.85f,
        "freeze account" to 0.80f,
        "account blocked" to 0.75f,
        "legal action" to 0.70f,
        "police station" to 0.65f,
        "court case" to 0.70f,
        "fir" to 0.70f,
        // Financial / Credential Phishing (English)
        "otp" to 0.85f,
        "one time password" to 0.85f,
        "upi" to 0.75f,
        "pin number" to 0.80f,
        "cvv" to 0.85f,
        "bank account" to 0.60f,
        "kyc" to 0.65f,
        "send money" to 0.80f,
        "transfer money" to 0.80f,
        "google pay" to 0.65f,
        "phonepe" to 0.65f,
        // Emergency / Panic Impersonation (English)
        "accident" to 0.75f,
        "hospital" to 0.65f,
        "emergency" to 0.60f,
        "kidnapped" to 0.95f,
        "ransom" to 0.95f,
        "bail money" to 0.90f,
        "injured" to 0.60f,
        // Transliterated Malayalam Scam Triggers
        "police pidichu" to 0.90f,
        "arrest cheyyum" to 0.90f,
        "case aakum" to 0.80f,
        "apakatam" to 0.75f,
        "apagadham" to 0.75f,
        "ashupathri" to 0.65f,
        "paisa ayakkuka" to 0.85f,
        "paisa ayakku" to 0.85f,
        "cash ayakkuka" to 0.85f,
        "otp parayu" to 0.90f,
        "otp number" to 0.85f,
        "account block" to 0.80f,
        "cyber cell" to 0.85f,
        "veetil parayaruth" to 0.85f,
        "aarodum parayaruth" to 0.85f
    )

    private val phoneticVariants: Map<String, String> = mapOf(
        "o t p" to "otp",
        "o.t.p" to "otp",
        "oh tee pee" to "otp",
        "u p i" to "upi",
        "u.p.i" to "upi",
        "c b i" to "cbi",
        "c.b.i" to "cbi",
        "see bee eye" to "cbi",
        "k y c" to "kyc",
        "c v v" to "cvv",
        "f i r" to "fir",
        "digital a rest" to "digital arrest",
        "police custard" to "police custody",
        "phone pay" to "phonepe",
        "g pay" to "google pay",
        "gpay" to "google pay",
        "arrest warrent" to "arrest warrant"
    )

    private fun normalizeText(text: String): String {
        var cleaned = text.lowercase()
            .replace(Regex("[^a-z0-9\\s.]"), " ")
            .replace(Regex("\\s+"), " ")
            .trim()
        for ((variant, canonical) in phoneticVariants) {
            cleaned = cleaned.replace(variant, canonical)
        }
        return cleaned
    }

    fun fuseScores(
        pSynth: Float,
        transcript: String,
        acousticVerdict: String = "UNCERTAIN"
    ): ScamIntentResult {
        val pSynthClamped = pSynth.coerceIn(0f, 1f)
        val normalized = normalizeText(transcript)

        val matchedKeywords = linkedSetOf<String>()
        val matchedWeights = mutableListOf<Float>()

        if (normalized.isNotEmpty()) {
            val words = normalized.split(" ")

            for ((keyword, weight) in scamKeywordWeights) {
                val exactRegex = Regex("\\b" + Regex.escape(keyword) + "\\b")
                if (exactRegex.containsMatchIn(normalized)) {
                    matchedKeywords.add(keyword)
                    matchedWeights.add(weight)
                    continue
                }

                // Skip fuzzy matching on very short acronyms (otp, upi, cbi, etc.)
                if (keyword.length <= 4) continue

                val kwTokens = keyword.split(" ")
                val n = kwTokens.size
                if (words.size < n) continue

                var bestRatio = 0f
                for (i in 0..(words.size - n)) {
                    val candidate = words.subList(i, i + n).joinToString(" ")
                    val ratio = similarityRatio(keyword, candidate)
                    if (ratio > bestRatio) bestRatio = ratio
                }
                if (bestRatio >= FUZZY_THRESHOLD) {
                    matchedKeywords.add(keyword)
                    matchedWeights.add(weight * 0.90f)
                }
            }
        }

        val pIntent = if (matchedWeights.isEmpty()) {
            0f
        } else {
            val sorted = matchedWeights.sortedDescending()
            min(1f, sorted[0] + 0.10f * (sorted.size - 1))
        }

        // Day 18 formula: Risk_final = 0.7 * P_synth + 0.3 * P_intent
        val riskFinal = (0.7f * pSynthClamped) + (0.3f * pIntent)
        val isBorderline = pSynthClamped in BORDERLINE_LOW..BORDERLINE_HIGH
        val hasKeywords = matchedKeywords.isNotEmpty()

        var escalated = false
        val finalVerdict = when {
            isBorderline && hasKeywords -> {
                escalated = true
                "SUSPICIOUS_THREAT"
            }
            riskFinal >= BORDERLINE_HIGH -> "SYNTHETIC"
            riskFinal <= BORDERLINE_LOW && !hasKeywords -> "REAL"
            // Escalates even when an unknown zero-shot clone gets a low acoustic score
            hasKeywords && pIntent >= 0.75f -> {
                escalated = true
                "SUSPICIOUS_THREAT"
            }
            else -> acousticVerdict
        }

        val kwList = matchedKeywords.sorted()
        val warningEn: String
        val warningMl: String
        if (kwList.isNotEmpty()) {
            val display = kwList.joinToString(", ") { "'${it.replaceFirstChar(Char::uppercase)}'" }
            warningEn = "Threat keyword(s) detected: $display. Do not share OTP, bank details, or transfer money."
            warningMl = "തട്ടിപ്പ് സൂചനയുള്ള വാക്കുകൾ കണ്ടെത്തി: $display. OTP, ബാങ്ക് വിവരങ്ങൾ എന്നിവ പങ്കിടുകയോ പണം അയക്കുകയോ ചെയ്യരുത്."
        } else {
            warningEn = "No high-risk scam or extortion keywords detected."
            warningMl = "തട്ടിപ്പ് സൂചനയുള്ള വാക്കുകൾ കണ്ടെത്തിയില്ല."
        }

        return ScamIntentResult(
            pSynth = pSynthClamped,
            pIntent = pIntent,
            riskFinal = riskFinal,
            borderlineAcoustic = isBorderline,
            escalatedToThreat = escalated,
            finalVerdict = finalVerdict,
            matchedKeywords = kwList,
            warningEn = warningEn,
            warningMl = warningMl
        )
    }

    private fun similarityRatio(a: String, b: String): Float {
        val maxLen = max(a.length, b.length)
        if (maxLen == 0) return 1f
        val dist = levenshtein(a, b)
        return (maxLen - dist).toFloat() / maxLen.toFloat()
    }

    private fun levenshtein(a: String, b: String): Int {
        val dp = IntArray(b.length + 1) { it }
        for (i in 1..a.length) {
            var prev = dp[0]
            dp[0] = i
            for (j in 1..b.length) {
                val temp = dp[j]
                val cost = if (a[i - 1] == b[j - 1]) 0 else 1
                dp[j] = min(min(dp[j] + 1, dp[j - 1] + 1), prev + cost)
                prev = temp
            }
        }
        return dp[b.length]
    }
}