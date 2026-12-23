package com.voxtrace.app.vault

import android.content.Context
import android.content.SharedPreferences
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sqrt

data class FamilyVoiceProfile(
    val id: String,
    val name: String,
    val relationship: String,
    val embedding: FloatArray,
    val pitchMean: Float,
    val pitchMin: Float,
    val pitchMax: Float,
    val centroidMean: Float,
    val spectralSlope: Float,
    val jitterLocal: Float,
    val shimmerLocal: Float,
    val hnrMean: Float,
    val deltaVar: Float,
    val enrolledAtMs: Long
)

data class VaultVerificationResult(
    val matchedProfile: FamilyVoiceProfile?,
    val identitySimilarity: Float,
    val isIdentityMatch: Boolean,
    val syntheticProbability: Float,
    val acousticDivergencePct: Float,
    val isLikelyClone: Boolean,
    val headlineEn: String,
    val headlineMl: String,
    val detailEn: String,
    val detailMl: String
)

// Encrypted local Family Voice Vault using Android EncryptedSharedPreferences.
// Performs two-stage verification:
//   1. Speaker identity cosine similarity
//   2. ONNX score OR Relative Acoustic Divergence (Δ) across Jitter, Shimmer,
//      HNR, delta_var, and Pitch F0 (catches zero-shot clones with low raw scores).
class FamilyVaultManager(context: Context) {

    companion object {
        private const val PREFS_NAME = "voxtrace_family_vault_enc"
        private const val KEY_PROFILES = "enrolled_profiles_json"
        private const val MATCH_THRESHOLD = 0.78f
        private const val DIVERGENCE_FLAG_PCT = 35f
        private const val LOW_PROB_DRIFT_FLAG = 0.0015f
    }

    private val prefs: SharedPreferences = createEncryptedPrefs(context)

    private fun createEncryptedPrefs(context: Context): SharedPreferences {
        val masterKey = MasterKey.Builder(context)
            .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
            .build()
        return EncryptedSharedPreferences.create(
            context,
            PREFS_NAME,
            masterKey,
            EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
            EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM
        )
    }

    fun getProfiles(): List<FamilyVoiceProfile> {
        val raw = prefs.getString(KEY_PROFILES, "[]") ?: "[]"
        val arr = JSONArray(raw)
        val out = ArrayList<FamilyVoiceProfile>(arr.length())
        for (i in 0 until arr.length()) {
            val obj = arr.getJSONObject(i)
            val embArr = obj.getJSONArray("embedding")
            val emb = FloatArray(embArr.length()) { idx -> embArr.getDouble(idx).toFloat() }
            out.add(
                FamilyVoiceProfile(
                    id = obj.getString("id"),
                    name = obj.getString("name"),
                    relationship = obj.getString("relationship"),
                    embedding = emb,
                    pitchMean = obj.getDouble("pitchMean").toFloat(),
                    pitchMin = obj.getDouble("pitchMin").toFloat(),
                    pitchMax = obj.getDouble("pitchMax").toFloat(),
                    centroidMean = obj.getDouble("centroidMean").toFloat(),
                    spectralSlope = obj.getDouble("spectralSlope").toFloat(),
                    jitterLocal = obj.getDouble("jitterLocal").toFloat(),
                    shimmerLocal = obj.getDouble("shimmerLocal").toFloat(),
                    hnrMean = obj.optDouble("hnrMean", 0.0).toFloat(),
                    deltaVar = obj.optDouble("deltaVar", 0.0).toFloat(),
                    enrolledAtMs = obj.getLong("enrolledAtMs")
                )
            )
        }
        return out
    }

    fun enrollProfile(name: String, relationship: String, features314: FloatArray): FamilyVoiceProfile {
        val existing = getProfiles().toMutableList()
        val id = "${name.lowercase().replace("[^a-z0-9]".toRegex(), "_")}_${System.currentTimeMillis()}"
        val profile = FamilyVoiceProfile(
            id = id,
            name = name.trim(),
            relationship = relationship.trim(),
            embedding = buildSpeakerEmbedding(features314),
            pitchMean = features314[288],
            pitchMin = features314[290],
            pitchMax = features314[291],
            centroidMean = features314[302],
            spectralSlope = features314[312],
            jitterLocal = features314[280],
            shimmerLocal = features314[284],
            hnrMean = features314[298],
            deltaVar = features314[296],
            enrolledAtMs = System.currentTimeMillis()
        )
        existing.removeAll {
            it.name.equals(profile.name, ignoreCase = true) &&
                    it.relationship.equals(profile.relationship, ignoreCase = true)
        }
        existing.add(0, profile)
        saveProfiles(existing)
        return profile
    }

    fun deleteProfile(id: String) {
        saveProfiles(getProfiles().filterNot { it.id == id })
    }

    fun verifyAgainstVault(
        features314: FloatArray,
        onnxSyntheticProb: Float
    ): VaultVerificationResult {
        val profiles = getProfiles()
        if (profiles.isEmpty()) {
            return VaultVerificationResult(
                matchedProfile = null,
                identitySimilarity = 0f,
                isIdentityMatch = false,
                syntheticProbability = onnxSyntheticProb,
                acousticDivergencePct = 0f,
                isLikelyClone = onnxSyntheticProb >= 0.55f,
                headlineEn = "No trusted voices enrolled yet.",
                headlineMl = "വിശ്വസനീയ ശബ്ദങ്ങൾ ഇതുവരെ ചേർത്തിട്ടില്ല.",
                detailEn = "Enroll at least one family member's 5-second baseline first.",
                detailMl = "ആദ്യം ഒരു കുടുംബാംഗത്തിന്റെ 5 സെക്കൻഡ് ശബ്ദം ചേർക്കുക."
            )
        }

        val suspectEmb = buildSpeakerEmbedding(features314)
        var bestProfile: FamilyVoiceProfile? = null
        var bestSim = -1f

        for (p in profiles) {
            val sim = cosineSimilarity(suspectEmb, p.embedding)
            if (sim > bestSim) {
                bestSim = sim
                bestProfile = p
            }
        }

        val isMatch = bestSim >= MATCH_THRESHOLD && bestProfile != null

        // Relative Acoustic Divergence (Δ) across key biological markers
        val (avgDivergencePct, divergedCount) = if (bestProfile != null) {
            computeDivergence(bestProfile, features314)
        } else {
            Pair(0f, 0)
        }

        // Flag clone if:
        //  (a) ONNX score is high (>= 0.55), OR
        //  (b) Identity matches AND physical metrics diverge >= 35% (2+ markers shifted), OR
        //  (c) Identity matches AND slight risk drift (>= 0.0015) co-occurs with divergence (>= 20%)
        val isClone = onnxSyntheticProb >= 0.55f ||
                (isMatch && avgDivergencePct >= DIVERGENCE_FLAG_PCT && divergedCount >= 2) ||
                (isMatch && onnxSyntheticProb >= LOW_PROB_DRIFT_FLAG && avgDivergencePct >= 20f)

        val simPct = (bestSim.coerceIn(0f, 1f) * 100f).toInt()
        val fakePct = (onnxSyntheticProb.coerceIn(0f, 1f) * 100f)
        val divPct = avgDivergencePct.toInt()

        return when {
            isMatch && isClone -> VaultVerificationResult(
                matchedProfile = bestProfile,
                identitySimilarity = bestSim,
                isIdentityMatch = true,
                syntheticProbability = onnxSyntheticProb,
                acousticDivergencePct = avgDivergencePct,
                isLikelyClone = true,
                headlineEn = "Matches ${bestProfile!!.relationship}'s voice — AI CLONE WARNING!",
                headlineMl = "${bestProfile.relationship}-ന്റെ ശബ്ദവുമായി സാമ്യമുണ്ട് — AI വ്യാജ ശബ്ദ മുന്നറിയിപ്പ്!",
                detailEn = "Identity: $simPct% • Acoustic Δ Divergence: $divPct% ($divergedCount markers) • Raw Risk: ${"%.2f".format(fakePct)}%. Call them back directly to verify.",
                detailMl = "സാമ്യം: $simPct% • ശബ്ദ വ്യതിയാനം (Δ): $divPct% • സാധ്യത: ${"%.2f".format(fakePct)}%. നേരിട്ട് വിളിച്ച് ഉറപ്പാക്കുക."
            )
            isMatch && !isClone -> VaultVerificationResult(
                matchedProfile = bestProfile,
                identitySimilarity = bestSim,
                isIdentityMatch = true,
                syntheticProbability = onnxSyntheticProb,
                acousticDivergencePct = avgDivergencePct,
                isLikelyClone = false,
                headlineEn = "Matches ${bestProfile!!.relationship}'s voice — Natural Human Speech",
                headlineMl = "${bestProfile.relationship}-ന്റെ ശബ്ദവുമായി സാമ്യമുണ്ട് — സ്വാഭാവിക മനുഷ്യ ശബ്ദം",
                detailEn = "Identity: $simPct% • Acoustic Δ Divergence: $divPct% • Raw Risk: ${"%.2f".format(fakePct)}%.",
                detailMl = "സാമ്യം: $simPct% • ശബ്ദ വ്യതിയാനം (Δ): $divPct% • സാധ്യത: ${"%.2f".format(fakePct)}%."
            )
            else -> VaultVerificationResult(
                matchedProfile = bestProfile,
                identitySimilarity = bestSim,
                isIdentityMatch = false,
                syntheticProbability = onnxSyntheticProb,
                acousticDivergencePct = avgDivergencePct,
                isLikelyClone = isClone,
                headlineEn = if (isClone) "Unknown Voice — AI Clone Patterns Detected" else "Unknown Voice — No Family Baseline Match",
                headlineMl = if (isClone) "അപരിചിത ശബ്ദം — AI വ്യാജ ശബ്ദ ലക്ഷണങ്ങൾ കണ്ടെത്തി" else "അപരിചിത ശബ്ദം — കുടുംബ ശബ്ദവുമായി സാമ്യമില്ല",
                detailEn = "Closest: ${bestProfile?.relationship ?: "--"} ($simPct% match) • Δ Divergence: $divPct% • Raw Risk: ${"%.2f".format(fakePct)}%.",
                detailMl = "ഏറ്റവും അടുത്തത്: ${bestProfile?.relationship ?: "--"} ($simPct%) • വ്യതിയാനം: $divPct%."
            )
        }
    }

    private fun computeDivergence(base: FamilyVoiceProfile, f: FloatArray): Pair<Float, Int> {
        val pairs = listOf(
            base.jitterLocal to f[280],
            base.shimmerLocal to f[284],
            base.hnrMean to f[298],
            base.deltaVar to f[296],
            base.pitchMean to f[288]
        )
        var totalPct = 0f
        var count = 0
        var shiftedOver30 = 0
        for ((ref, sus) in pairs) {
            val denom = max(abs(ref), 1e-4f)
            val pct = (abs(sus - ref) / denom * 100f).coerceAtMost(200f)
            totalPct += pct
            count++
            if (pct >= 30f) shiftedOver30++
        }
        val avg = if (count > 0) totalPct / count else 0f
        return Pair(avg, shiftedOver30)
    }

    private fun buildSpeakerEmbedding(f: FloatArray): FloatArray {
        val emb = FloatArray(16)
        for (i in 0 until 10) emb[i] = f.getOrElse(i * 2) { 0f }
        emb[10] = f.getOrElse(288) { 0f } / 300f
        emb[11] = f.getOrElse(290) { 0f } / 300f
        emb[12] = f.getOrElse(291) { 0f } / 400f
        emb[13] = f.getOrElse(302) { 0f } / 4000f
        emb[14] = f.getOrElse(312) { 0f } * 100f
        emb[15] = f.getOrElse(298) { 0f } / 30f
        return emb
    }

    private fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
        var dot = 0.0
        var normA = 0.0
        var normB = 0.0
        val len = minOf(a.size, b.size)
        for (i in 0 until len) {
            dot += a[i] * b[i]
            normA += a[i] * a[i]
            normB += b[i] * b[i]
        }
        val denom = sqrt(max(1e-12, normA)) * sqrt(max(1e-12, normB))
        return ((dot / denom).toFloat() + 1f) * 0.5f
    }

    private fun saveProfiles(profiles: List<FamilyVoiceProfile>) {
        val arr = JSONArray()
        for (p in profiles) {
            val embArr = JSONArray()
            for (v in p.embedding) embArr.put(v.toDouble())
            val obj = JSONObject().apply {
                put("id", p.id)
                put("name", p.name)
                put("relationship", p.relationship)
                put("embedding", embArr)
                put("pitchMean", p.pitchMean.toDouble())
                put("pitchMin", p.pitchMin.toDouble())
                put("pitchMax", p.pitchMax.toDouble())
                put("centroidMean", p.centroidMean.toDouble())
                put("spectralSlope", p.spectralSlope.toDouble())
                put("jitterLocal", p.jitterLocal.toDouble())
                put("shimmerLocal", p.shimmerLocal.toDouble())
                put("hnrMean", p.hnrMean.toDouble())
                put("deltaVar", p.deltaVar.toDouble())
                put("enrolledAtMs", p.enrolledAtMs)
            }
            arr.put(obj)
        }
        prefs.edit().putString(KEY_PROFILES, arr.toString()).apply()
    }
}