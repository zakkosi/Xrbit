package com.example.edgellm

import android.content.Context
import android.util.Log
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.asSharedFlow
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.atomic.AtomicBoolean

class LlmManager(private val context: Context) {

    private var llmInference: LlmInference? = null
    private val isGenerating = AtomicBoolean(false)

    private val MODEL_FILE_NAME = "qwen2.5_1.5b.task"
    private val MODEL_URL = "https://huggingface.co/litert-community/Qwen2.5-1.5B-Instruct/resolve/main/Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv1280.task"

    private val client = OkHttpClient()

    private val _responseFlow = MutableSharedFlow<String>(
        replay = 0,
        extraBufferCapacity = 64,
        onBufferOverflow = BufferOverflow.SUSPEND
    )
    val responseFlow = _responseFlow.asSharedFlow()

    suspend fun initialize(): String = withContext(Dispatchers.IO) {
        try {
            val internalModelFile = File(context.filesDir, MODEL_FILE_NAME)

            if (!internalModelFile.exists()) {
                val tmpFile = File("/data/local/tmp/$MODEL_FILE_NAME")
                if (tmpFile.exists()) {
                    _responseFlow.tryEmit("System: Copying model from local tmp...")
                    tmpFile.copyTo(internalModelFile, overwrite = true)
                } else {
                    _responseFlow.tryEmit("System: Model not found. Downloading...")
                    downloadModel(internalModelFile)
                }
            }

            val options = LlmInference.LlmInferenceOptions.builder()
                .setModelPath(internalModelFile.absolutePath)
                .setMaxTokens(1024)
                .setPreferredBackend(LlmInference.Backend.GPU)
                .build()

            llmInference = LlmInference.createFromOptions(context, options)
            "System: Success - LLM Ready"
        } catch (e: Exception) {
            Log.e("LlmManager", "Init Error", e)
            "Error: ${e.localizedMessage}"
        }
    }
    private fun downloadModel(outputFile: File) {
        val request = Request.Builder().url(MODEL_URL).build()
        val response = client.newCall(request).execute()

        if (!response.isSuccessful) throw Exception("HTTP Error: ${response.code}")

        response.body?.byteStream()?.use { inputStream ->
            FileOutputStream(outputFile).use { outputStream ->
                val buffer = ByteArray(8192)
                var bytesRead: Int
                var totalBytesRead = 0L
                val contentLength = response.body?.contentLength() ?: -1
                var lastReportedProgress = -1

                while (inputStream.read(buffer).also { bytesRead = it } != -1) {
                    outputStream.write(buffer, 0, bytesRead)
                    totalBytesRead += bytesRead

                    if (contentLength > 0) {
                        val progress = (totalBytesRead * 100 / contentLength).toInt()

                        if (progress != lastReportedProgress) {
                            _responseFlow.tryEmit("Downloading: $progress%")
                            lastReportedProgress = progress
                        }
                    }
                }
                outputStream.flush()
            }
        }
    }

    fun generateResponse(prompt: String) {
        val inference = llmInference ?: run {
            _responseFlow.tryEmit("Error: LLM Not Initialized")
            return
        }

        if (!isGenerating.compareAndSet(false, true)) return

        try {
            inference.generateResponseAsync(prompt) { partialResult, done ->
                _responseFlow.tryEmit(partialResult)
                if (done) {
                    isGenerating.set(false)
                    _responseFlow.tryEmit("<END>")
                }
            }
        } catch (e: Exception) {
            isGenerating.set(false)
            _responseFlow.tryEmit("Error: ${e.localizedMessage}")
        }
    }

    fun close() {
        llmInference?.close()
        llmInference = null
    }
}