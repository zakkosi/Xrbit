package com.example.edgellm

import android.Manifest
import android.bluetooth.*
import android.bluetooth.le.AdvertiseCallback
import android.bluetooth.le.AdvertiseData
import android.bluetooth.le.AdvertiseSettings
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.os.BatteryManager
import android.os.Build
import android.os.Bundle
import android.os.ParcelUuid
import android.os.PowerManager
import android.view.WindowManager
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.io.OutputStream
import java.net.Inet4Address
import java.net.NetworkInterface
import java.net.ServerSocket
import java.text.SimpleDateFormat
import java.util.*
import kotlin.concurrent.thread
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private lateinit var tvLog: TextView
    private lateinit var tvIpAddress: TextView
    private lateinit var llmManager: LlmManager

    private var lastDownloadLog: String = ""

    private val WIFI_PORT = 8888
    private val SERVICE_UUID = UUID.fromString("0000aaaa-0000-1000-8000-00805f9b34fb")
    private val CHAR_UUID    = UUID.fromString("0000dddd-0000-1000-8000-00805f9b34fb")
    private val CCCD_UUID    = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

    private var bluetoothManager: BluetoothManager? = null
    private var gattServer: BluetoothGattServer? = null
    private val connectedDevices = mutableSetOf<BluetoothDevice>()
    private var wifiOutputStream: OutputStream? = null
    private var inferenceStartTime: Long = 0

    private val batteryReceiver = object : BroadcastReceiver() {
        override fun onReceive(context: Context?, intent: Intent?) {
            if (intent?.action == Intent.ACTION_BATTERY_CHANGED) {
                val tempInt = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0)
                val temp = tempInt / 10.0f
                runOnUiThread {
                    tvIpAddress.text = "IP: ${getWifiIpAddress()} | $temp°C"
                }
            }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        tvLog = findViewById(R.id.tvLog)
        tvIpAddress = findViewById(R.id.tvIpAddress)

        llmManager = LlmManager(this)

        CoroutineScope(Dispatchers.IO).launch {
            llmManager.responseFlow.collect { message ->
                when {
                    message.startsWith("Downloading:") -> {
                        runOnUiThread { updateProgressLog(message) }
                    }
                    message.startsWith("System:") || message.startsWith("Success") || message.startsWith("Error") -> {
                        runOnUiThread {
                            lastDownloadLog = ""
                            appendLog(message)
                        }
                    }
                    message == "<END>" -> {
                        val stats = getDeviceStatus(System.currentTimeMillis() - inferenceStartTime)
                        broadcastMessage(stats)
                        broadcastMessage(message)
                    }
                    else -> broadcastMessage(message)
                }
            }
        }

        CoroutineScope(Dispatchers.IO).launch {
            val initStatus = llmManager.initialize()
            runOnUiThread { appendLog(initStatus) }
        }

        checkPermissionsAndStart()
        registerReceiver(batteryReceiver, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
    }

    private fun updateProgressLog(msg: String) {
        val currentText = tvLog.text.toString()
        if (lastDownloadLog.isNotEmpty() && currentText.contains(lastDownloadLog)) {
            tvLog.text = currentText.replace(lastDownloadLog, msg)
        } else {
            appendLog(msg)
        }
        lastDownloadLog = msg
    }

    private fun appendLog(msg: String) {
        val time = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date())
        runOnUiThread {
            tvLog.append("[$time] $msg\n")
            (tvLog.parent as? android.widget.ScrollView)?.post {
                (tvLog.parent as? android.widget.ScrollView)?.fullScroll(android.widget.ScrollView.FOCUS_DOWN)
            }
        }
    }

    private fun broadcastMessage(message: String) {
        connectedDevices.forEach { device -> sendBleNotification(device, message) }
        try {
            wifiOutputStream?.write(message.toByteArray())
            wifiOutputStream?.flush()
        } catch (e: Exception) {}
    }

    private fun handlePrompt(prompt: String) {
        if (prompt.trim() == "STATUS") {
            broadcastMessage(getDeviceStatus(0))
            broadcastMessage("<END>")
        } else {
            runOnUiThread { appendLog("Query received.") }
            inferenceStartTime = System.currentTimeMillis()
            llmManager.generateResponse(prompt)
        }
    }

    private fun getDeviceStatus(genDurationMs: Long = 0): String {
        return try {
            val intent = registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            val tempInt = intent?.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) ?: 0
            val temp = tempInt / 10.0f
            val level = intent?.getIntExtra(BatteryManager.EXTRA_LEVEL, -1) ?: -1
            val scale = intent?.getIntExtra(BatteryManager.EXTRA_SCALE, -1) ?: -1
            val batteryPct = if (level >= 0 && scale > 0) (level * 100 / scale.toFloat()).toInt() else 0
            val memInfo = android.os.Debug.MemoryInfo()
            android.os.Debug.getMemoryInfo(memInfo)
            val memMb = memInfo.totalPss / 1024
            val batteryManager = getSystemService(Context.BATTERY_SERVICE) as BatteryManager
            val currentNow = batteryManager.getLongProperty(BatteryManager.BATTERY_PROPERTY_CURRENT_NOW)
            val voltageMv = intent?.getIntExtra(BatteryManager.EXTRA_VOLTAGE, 3800) ?: 3800
            val amps = abs(currentNow) / 1_000_000.0
            val volts = voltageMv / 1000.0
            val watts = String.format(Locale.US, "%.2f", amps * volts)
            var thermalStatus = "NONE"
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val powerManager = getSystemService(Context.POWER_SERVICE) as PowerManager
                thermalStatus = when (powerManager.currentThermalStatus) {
                    PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
                    PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
                    PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE"
                    PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL"
                    else -> "NONE"
                }
            }
            "[STATS:$temp:$batteryPct:$memMb:$watts:$thermalStatus:$genDurationMs]"
        } catch (e: Exception) {
            "[STATS:0.0:0:0:0.0:ERROR:0]"
        }
    }

    private fun getWifiIpAddress(): String {
        try {
            Collections.list(NetworkInterface.getNetworkInterfaces()).forEach { intf ->
                if (intf.name.contains("wlan") || intf.name.contains("ap")) {
                    Collections.list(intf.inetAddresses).forEach { addr ->
                        if (!addr.isLoopbackAddress && addr is Inet4Address) return addr.hostAddress ?: ""
                    }
                }
            }
        } catch (e: Exception) {}
        return "No IP"
    }

    private fun startBleServer() {
        bluetoothManager = getSystemService(Context.BLUETOOTH_SERVICE) as BluetoothManager
        val gattCallback = object : BluetoothGattServerCallback() {
            override fun onConnectionStateChange(device: BluetoothDevice?, status: Int, newState: Int) {
                if (newState == BluetoothProfile.STATE_CONNECTED) {
                    device?.let { connectedDevices.add(it) }
                    runOnUiThread { appendLog("BLE Connected: ${device?.address}") }
                } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                    device?.let { connectedDevices.remove(it) }
                    runOnUiThread { appendLog("BLE Disconnected") }
                }
            }
            override fun onCharacteristicWriteRequest(device: BluetoothDevice?, requestId: Int, characteristic: BluetoothGattCharacteristic, preparedWrite: Boolean, responseNeeded: Boolean, offset: Int, value: ByteArray) {
                val hasPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    ActivityCompat.checkSelfPermission(this@MainActivity, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
                } else true
                if (responseNeeded && hasPermission) {
                    try {
                        gattServer?.sendResponse(device, requestId, BluetoothGatt.GATT_SUCCESS, 0, null)
                    } catch (e: SecurityException) {}
                }
                val msg = value.toString(Charsets.UTF_8)
                handlePrompt(msg)
            }
            override fun onDescriptorWriteRequest(device: BluetoothDevice?, requestId: Int, descriptor: BluetoothGattDescriptor?, preparedWrite: Boolean, responseNeeded: Boolean, offset: Int, value: ByteArray?) {
                val hasPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    ActivityCompat.checkSelfPermission(this@MainActivity, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
                } else true
                if (responseNeeded && hasPermission) {
                    try {
                        gattServer?.sendResponse(device, requestId, BluetoothGatt.GATT_SUCCESS, 0, null)
                    } catch (e: SecurityException) {}
                }
                runOnUiThread { appendLog("BLE Descriptor Written (Notifications enabled)") }
            }
        }
        val hasConnectPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ActivityCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
        } else true
        if (hasConnectPermission) {
            try {
                gattServer = bluetoothManager?.openGattServer(this, gattCallback)
                setupGattService()
                startAdvertising()
            } catch (e: SecurityException) {
                appendLog("Error: SecurityException during GATT initialization")
            }
        }
    }

    private fun setupGattService() {
        val service = BluetoothGattService(SERVICE_UUID, BluetoothGattService.SERVICE_TYPE_PRIMARY)
        val char = BluetoothGattCharacteristic(
            CHAR_UUID,
            BluetoothGattCharacteristic.PROPERTY_READ or BluetoothGattCharacteristic.PROPERTY_WRITE or BluetoothGattCharacteristic.PROPERTY_NOTIFY,
            BluetoothGattCharacteristic.PERMISSION_READ or BluetoothGattCharacteristic.PERMISSION_WRITE
        )
        val descriptor = BluetoothGattDescriptor(CCCD_UUID, BluetoothGattDescriptor.PERMISSION_READ or BluetoothGattDescriptor.PERMISSION_WRITE)
        char.addDescriptor(descriptor)
        service.addCharacteristic(char)
        val hasConnectPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ActivityCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
        } else true
        if (hasConnectPermission) {
            try {
                gattServer?.addService(service)
            } catch (e: SecurityException) {}
        }
    }

    private fun startAdvertising() {
        val advertiser = bluetoothManager?.adapter?.bluetoothLeAdvertiser
        val settings = AdvertiseSettings.Builder()
            .setAdvertiseMode(AdvertiseSettings.ADVERTISE_MODE_LOW_LATENCY)
            .setConnectable(true)
            .setTxPowerLevel(AdvertiseSettings.ADVERTISE_TX_POWER_MEDIUM)
            .build()
        val data = AdvertiseData.Builder()
            .setIncludeDeviceName(true)
            .addServiceUuid(ParcelUuid(SERVICE_UUID))
            .build()
        val hasAdvertisePermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ActivityCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_ADVERTISE) == PackageManager.PERMISSION_GRANTED
        } else true
        if (hasAdvertisePermission) {
            try {
                advertiser?.startAdvertising(settings, data, object : AdvertiseCallback() {
                    override fun onStartSuccess(settingsInEffect: AdvertiseSettings?) {
                        super.onStartSuccess(settingsInEffect)
                        runOnUiThread { appendLog("BLE Advertising Started") }
                    }
                    override fun onStartFailure(errorCode: Int) {
                        super.onStartFailure(errorCode)
                        runOnUiThread { appendLog("Error: BLE Advertising Failed ($errorCode)") }
                    }
                })
            } catch (e: SecurityException) {
                appendLog("Error: SecurityException during advertising")
            }
        }
    }

    private fun sendBleNotification(device: BluetoothDevice, message: String) {
        val service = gattServer?.getService(SERVICE_UUID)
        val char = service?.getCharacteristic(CHAR_UUID) ?: return
        val bytes = message.toByteArray()
        val mtu = 100
        var start = 0
        val hasConnectPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ActivityCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
        } else true
        while (start < bytes.size) {
            val end = if (start + mtu > bytes.size) bytes.size else start + mtu
            char.value = bytes.copyOfRange(start, end)
            if (hasConnectPermission) {
                try {
                    gattServer?.notifyCharacteristicChanged(device, char, false)
                } catch (e: SecurityException) {}
            }
            start += mtu
            Thread.sleep(1)
        }
    }

    private fun checkPermissionsAndStart() {
        val perms = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            arrayOf(Manifest.permission.BLUETOOTH_CONNECT, Manifest.permission.BLUETOOTH_ADVERTISE)
        } else {
            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION)
        }
        if (perms.all { ActivityCompat.checkSelfPermission(this, it) == PackageManager.PERMISSION_GRANTED }) {
            startServers()
        } else {
            ActivityCompat.requestPermissions(this, perms, 100)
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == 100 && grantResults.all { it == PackageManager.PERMISSION_GRANTED }) {
            startServers()
        }
    }

    private fun startServers() {
        startWifiServer()
        startBleServer()
    }

    private fun startWifiServer() {
        thread {
            try {
                val serverSocket = ServerSocket(WIFI_PORT)
                while (true) {
                    val client = serverSocket.accept()
                    wifiOutputStream = client.getOutputStream()
                    try {
                        val input = client.getInputStream()
                        val buffer = ByteArray(1024)
                        var bytesRead: Int
                        while (input.read(buffer).also { bytesRead = it } != -1) {
                            val msg = String(buffer, 0, bytesRead).trim()
                            if (msg.isNotEmpty()) handlePrompt(msg)
                        }
                    } catch (e: Exception) {
                    } finally {
                        wifiOutputStream = null
                        client.close()
                    }
                }
            } catch (e: Exception) { }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        try {
            unregisterReceiver(batteryReceiver)
        } catch (e: Exception) {}
        val hasConnectPermission = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            ActivityCompat.checkSelfPermission(this, Manifest.permission.BLUETOOTH_CONNECT) == PackageManager.PERMISSION_GRANTED
        } else true
        if (hasConnectPermission) {
            try {
                gattServer?.close()
            } catch (e: SecurityException) {}
        }
        llmManager.close()
    }
}