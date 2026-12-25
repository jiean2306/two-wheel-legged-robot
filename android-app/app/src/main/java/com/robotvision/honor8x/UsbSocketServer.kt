package com.robotvision.honor8x

import android.net.LocalServerSocket
import android.net.LocalSocket
import android.util.Log
import java.io.BufferedReader
import java.io.BufferedWriter
import java.io.IOException
import java.io.InputStreamReader
import java.io.OutputStreamWriter
import java.nio.charset.StandardCharsets
import java.util.concurrent.ArrayBlockingQueue
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offline USB transport using Android abstract UNIX domain socket.
 * Requires NO android.permission.INTERNET.
 *
 * Host/Pi connects via:
 *   adb forward tcp:5000 localabstract:robot_vision
 */
class UsbSocketServer(
    private val socketName: String = DEFAULT_SOCKET_NAME,
    private val listener: Listener
) {
    interface Listener {
        fun onClientConnected(connected: Boolean)
        fun onCommand(commandLine: String)
    }

    companion object {
        const val DEFAULT_SOCKET_NAME = "robot_vision"
        private const val TAG = "UsbSocketServer"
    }

    private val running = AtomicBoolean(false)
    // Capacity 1 with drop-oldest semantics guarantees minimal latency.
    private val outboundQueue = ArrayBlockingQueue<String>(1)

    @Volatile
    private var serverSocket: LocalServerSocket? = null

    @Volatile
    private var activeClient: LocalSocket? = null

    private var acceptThread: Thread? = null

    @Volatile
    var isClientConnected: Boolean = false
        private set

    fun start() {
        if (!running.compareAndSet(false, true)) return
        acceptThread = Thread({ runAcceptLoop() }, "UsbSocketAccept").apply {
            isDaemon = true
            start()
        }
    }

    fun stop() {
        if (!running.compareAndSet(true, false)) return
        closeQuietly(activeClient)
        activeClient = null
        try {
            serverSocket?.close()
        } catch (_: IOException) {
        }
        serverSocket = null
        acceptThread?.interrupt()
        acceptThread = null
        updateConnected(false)
    }

    fun enqueueLine(line: String) {
        if (!isClientConnected) return
        if (!outboundQueue.offer(line)) {
            outboundQueue.poll()
            outboundQueue.offer(line)
        }
    }

    private fun runAcceptLoop() {
        try {
            serverSocket = LocalServerSocket(socketName)
            Log.i(TAG, "Listening on localabstract:$socketName")
        } catch (e: IOException) {
            Log.e(TAG, "Failed to bind localabstract:$socketName", e)
            running.set(false)
            return
        }

        while (running.get()) {
            val client = try {
                serverSocket?.accept() ?: break
            } catch (e: IOException) {
                if (running.get()) {
                    Log.w(TAG, "Accept error: ${e.message}")
                }
                break
            }

            // Replace any stale previous client immediately.
            closeQuietly(activeClient)
            activeClient = client
            outboundQueue.clear()
            updateConnected(true)
            Log.i(TAG, "Pi/host connected over USB abstract socket")

            handleClient(client)

            if (activeClient === client) {
                activeClient = null
                updateConnected(false)
            }
            closeQuietly(client)
            Log.i(TAG, "Pi/host disconnected")
        }
    }

    private fun handleClient(client: LocalSocket) {
        val readerThread = Thread({
            try {
                BufferedReader(InputStreamReader(client.inputStream, StandardCharsets.UTF_8)).use { reader ->
                    while (running.get() && activeClient === client) {
                        val line = reader.readLine() ?: break
                        val trimmed = line.trim()
                        if (trimmed.isEmpty()) continue
                        if (trimmed.equals("PING", ignoreCase = true)) {
                            enqueueLine("{\"type\":\"pong\",\"ts_ms\":${System.currentTimeMillis()}}")
                        } else {
                            listener.onCommand(trimmed)
                        }
                    }
                }
            } catch (_: IOException) {
            } finally {
                closeQuietly(client)
            }
        }, "UsbSocketReader").apply {
            isDaemon = true
            start()
        }

        try {
            BufferedWriter(OutputStreamWriter(client.outputStream, StandardCharsets.UTF_8)).use { writer ->
                while (running.get() && activeClient === client) {
                    val msg = outboundQueue.poll(250, TimeUnit.MILLISECONDS) ?: continue
                    writer.write(msg)
                    writer.write('\n'.code)
                    writer.flush()
                }
            }
        } catch (_: IOException) {
        } finally {
            readerThread.interrupt()
        }
    }

    private fun updateConnected(connected: Boolean) {
        if (isClientConnected != connected) {
            isClientConnected = connected
            listener.onClientConnected(connected)
        }
    }

    private fun closeQuietly(socket: LocalSocket?) {
        if (socket == null) return
        try {
            socket.shutdownInput()
        } catch (_: Exception) {
        }
        try {
            socket.shutdownOutput()
        } catch (_: Exception) {
        }
        try {
            socket.close()
        } catch (_: Exception) {
        }
    }
}
