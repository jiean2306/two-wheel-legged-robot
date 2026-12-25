#include <android/asset_manager_jni.h>
#include <jni.h>
#include <cstdint>
#include <vector>

#include "yolo_ncnn.h"

using robot_vision::DetBox;
using robot_vision::YoloNcnn;

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_robotvision_honor8x_YoloNcnnDetector_nativeInit(
    JNIEnv* env,
    jobject /* thiz */,
    jobject assetManager,
    jstring paramPath,
    jstring binPath,
    jint inputSize,
    jint numClasses,
    jint numThreads
) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr || !paramPath || !binPath) {
        return 0;
    }

    const char* param_c = env->GetStringUTFChars(paramPath, nullptr);
    const char* bin_c = env->GetStringUTFChars(binPath, nullptr);

    auto* detector = new YoloNcnn();
    const bool ok = detector->loadFromAssets(mgr, param_c, bin_c, inputSize, numClasses, numThreads);

    env->ReleaseStringUTFChars(paramPath, param_c);
    env->ReleaseStringUTFChars(binPath, bin_c);

    if (!ok) {
        delete detector;
        return 0;
    }
    return reinterpret_cast<jlong>(detector);
}

JNIEXPORT jfloatArray JNICALL
Java_com_robotvision_honor8x_YoloNcnnDetector_nativeDetectYuv(
    JNIEnv* env,
    jobject /* thiz */,
    jlong handle,
    jobject yBuffer, jint yRowStride,
    jobject uBuffer, jint uRowStride, jint uPixelStride,
    jobject vBuffer, jint vRowStride, jint vPixelStride,
    jint width, jint height,
    jint rotationDeg,
    jfloat confThresh,
    jfloat nmsThresh,
    jintArray allowedClasses,
    jintArray outMeta
) {
    auto* detector = reinterpret_cast<YoloNcnn*>(handle);
    if (!detector || !detector->isLoaded() || !yBuffer || !uBuffer || !vBuffer) {
        return env->NewFloatArray(0);
    }

    const auto* y_ptr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yBuffer));
    const auto* u_ptr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uBuffer));
    const auto* v_ptr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(vBuffer));

    const jlong y_cap = env->GetDirectBufferCapacity(yBuffer);
    const jlong u_cap = env->GetDirectBufferCapacity(uBuffer);
    const jlong v_cap = env->GetDirectBufferCapacity(vBuffer);

    if (!y_ptr || !u_ptr || !v_ptr || y_cap <= 0 || u_cap <= 0 || v_cap <= 0) {
        return env->NewFloatArray(0);
    }

    std::vector<int> allowed;
    if (allowedClasses != nullptr) {
        const jsize len = env->GetArrayLength(allowedClasses);
        if (len > 0) {
            allowed.resize(static_cast<size_t>(len));
            env->GetIntArrayRegion(allowedClasses, 0, len, allowed.data());
        }
    }

    int upright_w = width;
    int upright_h = height;

    const std::vector<DetBox> boxes = detector->detectYuv420(
        y_ptr, static_cast<int>(y_cap), yRowStride,
        u_ptr, static_cast<int>(u_cap), uRowStride, uPixelStride,
        v_ptr, static_cast<int>(v_cap), vRowStride, vPixelStride,
        width, height,
        rotationDeg,
        confThresh,
        nmsThresh,
        allowed,
        &upright_w,
        &upright_h
    );

    if (outMeta != nullptr && env->GetArrayLength(outMeta) >= 2) {
        jint meta[2] = {upright_w, upright_h};
        env->SetIntArrayRegion(outMeta, 0, 2, meta);
    }

    const jsize float_count = static_cast<jsize>(boxes.size() * 6);
    jfloatArray out_arr = env->NewFloatArray(float_count);
    if (!out_arr || float_count == 0) {
        return out_arr;
    }

    std::vector<jfloat> packed(static_cast<size_t>(float_count));
    for (size_t i = 0; i < boxes.size(); ++i) {
        const size_t base = i * 6;
        packed[base + 0] = static_cast<jfloat>(boxes[i].class_id);
        packed[base + 1] = boxes[i].conf;
        packed[base + 2] = boxes[i].cx;
        packed[base + 3] = boxes[i].cy;
        packed[base + 4] = boxes[i].w;
        packed[base + 5] = boxes[i].h;
    }

    env->SetFloatArrayRegion(out_arr, 0, float_count, packed.data());
    return out_arr;
}

JNIEXPORT void JNICALL
Java_com_robotvision_honor8x_YoloNcnnDetector_nativeRelease(
    JNIEnv* /* env */,
    jobject /* thiz */,
    jlong handle
) {
    auto* detector = reinterpret_cast<YoloNcnn*>(handle);
    delete detector;
}

}  // extern "C"
