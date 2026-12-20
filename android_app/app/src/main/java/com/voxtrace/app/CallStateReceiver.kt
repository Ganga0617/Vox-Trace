package com.voxtrace.app

import android.Manifest
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.telephony.PhoneStateListener
import android.telephony.TelephonyCallback
import android.telephony.TelephonyManager
import android.util.Log
import androidx.core.content.ContextCompat

class CallStateReceiver : BroadcastReceiver() {

    companion object {
        private const val TAG = "VoxTrace-CallState"
        private var lastState: String? = null

        // Modern TelephonyCallback reference (Android 12+ / API 31+)
        private var telephonyCallback: TelephonyCallback? = null

        // Legacy PhoneStateListener reference (Android 8–11 / API 26–30)
        @Suppress("DEPRECATION")
        private var legacyListener: PhoneStateListener? = null

        fun handleCallState(context: Context, state: Int, source: String) {
            when (state) {
                TelephonyManager.CALL_STATE_RINGING -> {
                    Log.i(TAG, "[$source] CALL_STATE_RINGING (incoming call)")
                }
                TelephonyManager.CALL_STATE_OFFHOOK -> {
                    Log.i(TAG, "[$source] CALL_STATE_OFFHOOK — waking up ForensicMonitorService")
                    ForensicMonitorService.startService(context.applicationContext)
                }
                TelephonyManager.CALL_STATE_IDLE -> {
                    Log.i(TAG, "[$source] CALL_STATE_IDLE — stopping ForensicMonitorService")
                    ForensicMonitorService.stopService(context.applicationContext)
                }
            }
        }

        fun registerListener(context: Context) {
            if (ContextCompat.checkSelfPermission(context, Manifest.permission.READ_PHONE_STATE)
                != PackageManager.PERMISSION_GRANTED
            ) {
                Log.w(TAG, "READ_PHONE_STATE not granted yet; skipping listener registration.")
                return
            }

            val tm = context.getSystemService(Context.TELEPHONY_SERVICE) as TelephonyManager
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                if (telephonyCallback != null) return
                val callback = object : TelephonyCallback(), TelephonyCallback.CallStateListener {
                    override fun onCallStateChanged(state: Int) {
                        handleCallState(context, state, "TelephonyCallback")
                    }
                }
                telephonyCallback = callback
                tm.registerTelephonyCallback(context.mainExecutor, callback)
                Log.i(TAG, "Registered TelephonyCallback (API 31+).")
            } else {
                if (legacyListener != null) return
                @Suppress("DEPRECATION")
                val listener = object : PhoneStateListener() {
                    @Deprecated("Deprecated in Java")
                    override fun onCallStateChanged(state: Int, phoneNumber: String?) {
                        handleCallState(context, state, "PhoneStateListener")
                    }
                }
                legacyListener = listener
                @Suppress("DEPRECATION")
                tm.listen(listener, PhoneStateListener.LISTEN_CALL_STATE)
                Log.i(TAG, "Registered legacy PhoneStateListener (API < 31).")
            }
        }

        fun unregisterListener(context: Context) {
            val tm = context.getSystemService(Context.TELEPHONY_SERVICE) as TelephonyManager
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                telephonyCallback?.let {
                    tm.unregisterTelephonyCallback(it)
                    telephonyCallback = null
                    Log.i(TAG, "Unregistered TelephonyCallback.")
                }
            } else {
                legacyListener?.let {
                    @Suppress("DEPRECATION")
                    tm.listen(it, PhoneStateListener.LISTEN_NONE)
                    legacyListener = null
                    Log.i(TAG, "Unregistered legacy PhoneStateListener.")
                }
            }
        }
    }

    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action != TelephonyManager.ACTION_PHONE_STATE_CHANGED) return

        val stateStr = intent.getStringExtra(TelephonyManager.EXTRA_STATE) ?: return
        if (stateStr == lastState) return
        lastState = stateStr

        val stateInt = when (stateStr) {
            TelephonyManager.EXTRA_STATE_RINGING -> TelephonyManager.CALL_STATE_RINGING
            TelephonyManager.EXTRA_STATE_OFFHOOK -> TelephonyManager.CALL_STATE_OFFHOOK
            TelephonyManager.EXTRA_STATE_IDLE -> TelephonyManager.CALL_STATE_IDLE
            else -> return
        }
        handleCallState(context, stateInt, "BroadcastReceiver")
    }
}