package com.robotvision.honor8x

import android.app.PendingIntent
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.hardware.usb.UsbDevice
import android.hardware.usb.UsbDeviceConnection
import android.hardware.usb.UsbManager
import android.os.Build
import android.util.Log
import androidx.core.content.ContextCompat
import com.hoho.android.usbserial.driver.CdcAcmSerialDriver
import com.hoho.android.usbserial.driver.ProbeTable
import com.hoho.android.usbserial.driver.UsbSerialDriver
import com.hoho.android.usbserial.driver.UsbSerialPort
import com.hoho.android.usbserial.driver.UsbSerialProber
import java.io.IOException

/**
 * Wired USB OTG Serial bridge from Honor 8X directly to ESP32 (no Raspberry Pi needed).
 * Supports CP210x, CH340/CH341/CH9102, FTDI, PL2303, and Espressif native USB CDC-ACM.
 */
class UsbSerialMcuBridge(
    private val context: Context,
    private val baudRate: Int = DEFAULT_BAUD,
    private val onStatusChanged: (String, Boolean) -> Unit
) {
    companion object {
        private const val TAG = "UsbSerialMcuBridge"
        private const val ACTION_USB_PERMISSION = "com.robotvision.honor8x.USB_PERMISSION"
        const val DEFAULT_BAUD = 115200
        private const val WRITE_TIMEOUT_MS = 100
    }

    private val usbManager = context.getSystemService(Context.USB_SERVICE) as UsbManager
    private val fallbackProber: UsbSerialProber = buildEspressifFallbackProber()
    private val lock = Any()

    private var connection: UsbDeviceConnection? = null
    private var serialPort: UsbSerialPort? = null
    private var receiverRegistered = false

    @Volatile
    var isConnected: Boolean = false
        private set

    @Volatile
    var statusLabel: String = "NO USB"
        private set

    private val usbReceiver = object : BroadcastReceiver() {
        override fun onReceive(ctx: Context?, intent: Intent?) {
            val action = intent?.action ?: return
            val device: UsbDevice? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                intent.getParcelableExtra(UsbManager.EXTRA_DEVICE, UsbDevice::class.java)
            } else {
                @Suppress("DEPRECATION")
                intent.getParcelableExtra(UsbManager.EXTRA_DEVICE)
            }

            when (action) {
                UsbManager.ACTION_USB_DEVICE_ATTACHED -> {
                    Log.i(TAG, "USB device attached: ${device?.deviceName}")
                    tryConnectExisting()
                }
                UsbManager.ACTION_USB_DEVICE_DETACHED -> {
                    if (device != null && serialPort?.driver?.device?.deviceId == device.deviceId) {
                        Log.i(TAG, "ESP32 USB device detached")
                        closePort()
                        updateStatus("NO USB", false)
                    }
                }
                ACTION_USB_PERMISSION -> {
                    val granted = intent.getBooleanExtra(UsbManager.EXTRA_PERMISSION_GRANTED, false)
                    if (granted && device != null) {
                        Log.i(TAG, "USB permission granted for ${device.deviceName}")
                        openDevice(device)
                    } else {
                        Log.w(TAG, "USB permission denied for ${device?.deviceName}")
                        updateStatus("DENIED", false)
                    }
                }
            }
        }
    }

    fun start() {
        if (!receiverRegistered) {
            val filter = IntentFilter().apply {
                addAction(UsbManager.ACTION_USB_DEVICE_ATTACHED)
                addAction(UsbManager.ACTION_USB_DEVICE_DETACHED)
                addAction(ACTION_USB_PERMISSION)
            }
            ContextCompat.registerReceiver(
                context,
                usbReceiver,
                filter,
                ContextCompat.RECEIVER_EXPORTED
            )
            receiverRegistered = true
        }
        tryConnectExisting()
    }

    fun stop(safeStopPacket: ByteArray? = null) {
        if (safeStopPacket != null && isConnected) {
            sendPacket(safeStopPacket)
        }
        closePort()
        if (receiverRegistered) {
            try {
                context.unregisterReceiver(usbReceiver)
            } catch (_: IllegalArgumentException) {
            }
            receiverRegistered = false
        }
        updateStatus("STOPPED", false)
    }

    fun tryConnectExisting() {
        synchronized(lock) {
            if (isConnected && serialPort != null) return
        }
        val driver = findFirstDriver()
        if (driver == null) {
            updateStatus("NO USB", false)
            return
        }
        val device = driver.device
        if (usbManager.hasPermission(device)) {
            openDevice(device)
        } else {
            updateStatus("ASK PERM", false)
            requestPermission(device)
        }
    }

    fun sendPacket(pkt: ByteArray): Boolean {
        val port = synchronized(lock) { serialPort } ?: return false
        return try {
            port.write(pkt, WRITE_TIMEOUT_MS)
            true
        } catch (e: IOException) {
            Log.w(TAG, "USB serial write failed: ${e.message}")
            closePort()
            updateStatus("NO USB", false)
            false
        }
    }

    private fun openDevice(device: UsbDevice) {
        val driver = probeDevice(device) ?: run {
            updateStatus("UNSUPPORTED", false)
            return
        }
        val port = driver.ports.firstOrNull() ?: run {
            updateStatus("NO PORT", false)
            return
        }

        val conn = usbManager.openDevice(device)
        if (conn == null) {
            Log.w(TAG, "usbManager.openDevice returned null")
            updateStatus("OPEN ERR", false)
            return
        }

        synchronized(lock) {
            closePortLocked()
            try {
                port.open(conn)
                port.setParameters(
                    baudRate,
                    UsbSerialPort.DATABITS_8,
                    UsbSerialPort.STOPBITS_1,
                    UsbSerialPort.PARITY_NONE
                )
                // Critical for ESP32: keep DTR & RTS low so opening serial doesn't reset into bootloader.
                try {
                    port.dtr = false
                    port.rts = false
                } catch (_: Exception) {
                }
                connection = conn
                serialPort = port
                val shortName = String.format("0x%04X", device.vendorId)
                Log.i(TAG, "Connected to ESP32 USB serial ($shortName) @ $baudRate baud")
                updateStatus("OK $baudRate", true)
            } catch (e: Exception) {
                Log.e(TAG, "Failed to open serial port: ${e.message}", e)
                try {
                    port.close()
                } catch (_: Exception) {
                }
                try {
                    conn.close()
                } catch (_: Exception) {
                }
                updateStatus("PORT ERR", false)
            }
        }
    }

    private fun requestPermission(device: UsbDevice) {
        val flags = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            PendingIntent.FLAG_MUTABLE
        } else {
            PendingIntent.FLAG_UPDATE_CURRENT
        }
        val pi = PendingIntent.getBroadcast(
            context,
            0,
            Intent(ACTION_USB_PERMISSION).setPackage(context.packageName),
            flags
        )
        usbManager.requestPermission(device, pi)
    }

    private fun findFirstDriver(): UsbSerialDriver? {
        val defaultDrivers = UsbSerialProber.getDefaultProber().findAllDrivers(usbManager)
        if (defaultDrivers.isNotEmpty()) return defaultDrivers.first()
        val fallbackDrivers = fallbackProber.findAllDrivers(usbManager)
        return fallbackDrivers.firstOrNull()
    }

    private fun probeDevice(device: UsbDevice): UsbSerialDriver? {
        return UsbSerialProber.getDefaultProber().probeDevice(device)
            ?: fallbackProber.probeDevice(device)
    }

    private fun buildEspressifFallbackProber(): UsbSerialProber {
        val table = ProbeTable()
        // Espressif native USB CDC-ACM (ESP32-S2 / S3 / C3 / C6)
        table.addProduct(0x303A, 0x1001, CdcAcmSerialDriver::class.java)
        table.addProduct(0x303A, 0x0002, CdcAcmSerialDriver::class.java)
        table.addProduct(0x303A, 0x4001, CdcAcmSerialDriver::class.java)
        table.addProduct(0x303A, 0x8000, CdcAcmSerialDriver::class.java)
        return UsbSerialProber(table)
    }

    private fun closePort() {
        synchronized(lock) {
            closePortLocked()
        }
    }

    private fun closePortLocked() {
        try {
            serialPort?.close()
        } catch (_: Exception) {
        }
        serialPort = null
        try {
            connection?.close()
        } catch (_: Exception) {
        }
        connection = null
    }

    private fun updateStatus(label: String, connected: Boolean) {
        statusLabel = label
        isConnected = connected
        onStatusChanged(label, connected)
    }
}
