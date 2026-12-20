package com.voxtrace.app

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

class OnboardingActivity : AppCompatActivity() {

    private var isMalayalam = false

    private lateinit var btnLangToggle: Button
    private lateinit var tvAppTitle: TextView
    private lateinit var tvPrivacyTitle: TextView
    private lateinit var tvPrivacyPromise: TextView
    private lateinit var tvStepIndicator: TextView
    private lateinit var progressSteps: ProgressBar

    private lateinit var tvMicTitle: TextView
    private lateinit var tvMicDesc: TextView
    private lateinit var tvMicStatus: TextView
    private lateinit var btnMicAllow: Button

    private lateinit var tvPhoneTitle: TextView
    private lateinit var tvPhoneDesc: TextView
    private lateinit var tvPhoneStatus: TextView
    private lateinit var btnPhoneAllow: Button

    private lateinit var tvOverlayTitle: TextView
    private lateinit var tvOverlayDesc: TextView
    private lateinit var tvOverlayStatus: TextView
    private lateinit var btnOverlayAllow: Button

    private lateinit var tvBatteryTip: TextView
    private lateinit var btnContinue: Button

    private val micPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { refreshUI() }

    private val phonePermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { refreshUI() }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // If all 3 permissions are already granted, jump straight to Dashboard
        if (hasAllPermissions()) {
            openDashboard()
            return
        }

        setContentView(R.layout.activity_onboarding)
        bindViews()
        setupClickListeners()
        refreshUI()
    }

    // Automatically re-check Overlay permission when returning from Settings
    override fun onResume() {
        super.onResume()
        if (::btnContinue.isInitialized) {
            refreshUI()
        }
    }

    private fun bindViews() {
        btnLangToggle = findViewById(R.id.btnLangToggle)
        tvAppTitle = findViewById(R.id.tvAppTitle)
        tvPrivacyTitle = findViewById(R.id.tvPrivacyTitle)
        tvPrivacyPromise = findViewById(R.id.tvPrivacyPromise)
        tvStepIndicator = findViewById(R.id.tvStepIndicator)
        progressSteps = findViewById(R.id.progressSteps)

        tvMicTitle = findViewById(R.id.tvMicTitle)
        tvMicDesc = findViewById(R.id.tvMicDesc)
        tvMicStatus = findViewById(R.id.tvMicStatus)
        btnMicAllow = findViewById(R.id.btnMicAllow)

        tvPhoneTitle = findViewById(R.id.tvPhoneTitle)
        tvPhoneDesc = findViewById(R.id.tvPhoneDesc)
        tvPhoneStatus = findViewById(R.id.tvPhoneStatus)
        btnPhoneAllow = findViewById(R.id.btnPhoneAllow)

        tvOverlayTitle = findViewById(R.id.tvOverlayTitle)
        tvOverlayDesc = findViewById(R.id.tvOverlayDesc)
        tvOverlayStatus = findViewById(R.id.tvOverlayStatus)
        btnOverlayAllow = findViewById(R.id.btnOverlayAllow)

        tvBatteryTip = findViewById(R.id.tvBatteryTip)
        btnContinue = findViewById(R.id.btnContinue)
    }

    private fun setupClickListeners() {
        btnLangToggle.setOnClickListener {
            isMalayalam = !isMalayalam
            refreshUI()
        }

        btnMicAllow.setOnClickListener {
            if (!hasMicPermission()) {
                micPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
            }
        }

        btnPhoneAllow.setOnClickListener {
            if (!hasPhonePermission()) {
                phonePermissionLauncher.launch(Manifest.permission.READ_PHONE_STATE)
            }
        }

        btnOverlayAllow.setOnClickListener {
            if (!hasOverlayPermission()) {
                val intent = Intent(
                    Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                    Uri.parse("package:$packageName")
                )
                startActivity(intent)
            }
        }

        btnContinue.setOnClickListener {
            if (hasAllPermissions()) {
                openDashboard()
            }
        }
    }

    private fun refreshUI() {
        val micOk = hasMicPermission()
        val phoneOk = hasPhonePermission()
        val overlayOk = hasOverlayPermission()

        val completed = (if (micOk) 1 else 0) + (if (phoneOk) 1 else 0) + (if (overlayOk) 1 else 0)
        progressSteps.progress = completed

        if (isMalayalam) {
            btnLangToggle.text = "English"
            tvAppTitle.text = "വോക്സ്ട്രേസ് ഷീൽഡ്"
            tvPrivacyTitle.text = "ഫോണിൽ തന്നെ സുരക്ഷിതം"
            tvPrivacyPromise.text = "നിങ്ങളുടെ ശബ്ദം ഫോണിന് പുറത്തേക്ക് പോകില്ല. ക്ലൗഡ് അപ്‌ലോഡ് ഇല്ല, ഇന്റർനെറ്റ് ആവശ്യമില്ല."
            tvMicTitle.text = "1. മൈക്രോഫോൺ അനുമതി"
            tvMicDesc.text = "കോളുകളിൽ AI വ്യാജ ശബ്ദം തിരിച്ചറിയാൻ മൈക്രോഫോൺ അനുമതി നൽകുക."
            tvPhoneTitle.text = "2. കോൾ തിരിച്ചറിയൽ"
            tvPhoneDesc.text = "ഒരു കോൾ വരുമ്പോൾ സുരക്ഷാ പരിശോധന സ്വയം തുടങ്ങാൻ സഹായിക്കുന്നു."
            tvOverlayTitle.text = "3. മുന്നറിയിപ്പ് ബാനർ"
            tvOverlayDesc.text = "വ്യാജ ശബ്ദം കണ്ടെത്തിയാൽ സ്ക്രീനിൽ ചുവന്ന മുന്നറിയിപ്പ് കാണിക്കാൻ സെറ്റിംഗ്സിൽ VoxTrace ഓൺ ചെയ്ത് തിരികെ വരിക."
            tvBatteryTip.text = "ബാറ്ററി ടിപ്പ്: കോൾ ഇല്ലാത്തപ്പോൾ VoxTrace നിശബ്ദമായിരിക്കും; ബാറ്ററി ഉപയോഗം കുറവാണ്."
            btnContinue.text = "ഡാഷ്‌ബോർഡിലേക്ക് കടക്കുക"

            tvStepIndicator.text = when {
                !micOk -> "ഘട്ടം 1 / 3: മൈക്രോഫോൺ അനുവദിക്കുക"
                !phoneOk -> "ഘട്ടം 2 / 3: കോൾ തിരിച്ചറിയൽ അനുവദിക്കുക"
                !overlayOk -> "ഘട്ടം 3 / 3: മുന്നറിയിപ്പ് ബാനർ അനുവദിക്കുക"
                else -> "എല്ലാം സജ്ജമായി! ഡാഷ്‌ബോർഡിലേക്ക് കടക്കാം."
            }

            updateCardState(micOk, tvMicStatus, btnMicAllow, "✔ അനുവദിച്ചു", "സ്ഥിതി: കാത്തിരിക്കുന്നു", "ടാപ്പ് 1: മൈക്രോഫോൺ അനുവദിക്കുക")
            updateCardState(phoneOk, tvPhoneStatus, btnPhoneAllow, "✔ അനുവദിച്ചു", "സ്ഥിതി: കാത്തിരിക്കുന്നു", "ടാപ്പ് 2: കോൾ തിരിച്ചറിയൽ അനുവദിക്കുക")
            updateCardState(overlayOk, tvOverlayStatus, btnOverlayAllow, "✔ അനുവദിച്ചു", "സ്ഥിതി: കാത്തിരിക്കുന്നു", "ടാപ്പ് 3: ബാനർ അനുവദിക്കുക")
        } else {
            btnLangToggle.text = "മലയാളം"
            tvAppTitle.text = "VoxTrace Shield"
            tvPrivacyTitle.text = "On-Device Privacy"
            tvPrivacyPromise.text = "Your voice stays on your phone. Zero cloud upload. No internet required."
            tvMicTitle.text = "1. Microphone Access"
            tvMicDesc.text = "Needed to check live calls for AI voice clones locally on your phone."
            tvPhoneTitle.text = "2. Call Detection"
            tvPhoneDesc.text = "Tells VoxTrace when a phone call starts so it can protect you automatically."
            tvOverlayTitle.text = "3. Alert Banner Over Calls"
            tvOverlayDesc.text = "Lets VoxTrace show a red warning banner if a scammer voice is detected. Opens Settings — toggle VoxTrace ON and press Back."
            tvBatteryTip.text = "Battery Tip: VoxTrace stays asleep until a call starts, keeping battery and memory use low."
            btnContinue.text = "Continue to Dashboard"

            tvStepIndicator.text = when {
                !micOk -> "Step 1 of 3: Allow Microphone"
                !phoneOk -> "Step 2 of 3: Allow Call Detection"
                !overlayOk -> "Step 3 of 3: Allow Alert Banner"
                else -> "All 3 steps complete! Ready to open dashboard."
            }

            updateCardState(micOk, tvMicStatus, btnMicAllow, "✔ Granted", "Status: Waiting", "Tap 1: Allow Microphone")
            updateCardState(phoneOk, tvPhoneStatus, btnPhoneAllow, "✔ Granted", "Status: Waiting", "Tap 2: Allow Call Detection")
            updateCardState(overlayOk, tvOverlayStatus, btnOverlayAllow, "✔ Granted", "Status: Waiting", "Tap 3: Allow Alert Banner")
        }

        val allDone = hasAllPermissions()
        btnContinue.isEnabled = allDone
        btnContinue.alpha = if (allDone) 1.0f else 0.5f
    }

    private fun updateCardState(
        granted: Boolean,
        statusView: TextView,
        button: Button,
        grantedText: String,
        waitingText: String,
        tapText: String
    ) {
        if (granted) {
            statusView.text = grantedText
            statusView.setTextColor(Color.parseColor("#16A34A"))
            button.text = grantedText
            button.isEnabled = false
            button.setBackgroundColor(Color.parseColor("#16A34A"))
        } else {
            statusView.text = waitingText
            statusView.setTextColor(Color.parseColor("#B45309"))
            button.text = tapText
            button.isEnabled = true
            button.setBackgroundColor(Color.parseColor("#2563EB"))
        }
    }

    private fun hasMicPermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED

    private fun hasPhonePermission(): Boolean =
        ContextCompat.checkSelfPermission(this, Manifest.permission.READ_PHONE_STATE) == PackageManager.PERMISSION_GRANTED

    private fun hasOverlayPermission(): Boolean =
        Settings.canDrawOverlays(this)

    private fun hasAllPermissions(): Boolean =
        hasMicPermission() && hasPhonePermission() && hasOverlayPermission()

    private fun openDashboard() {
        startActivity(Intent(this, MainActivity::class.java))
        finish()
    }
}