#include "yolo_ncnn.h"

#include <android/log.h>
#include <cstring>

#include "cpu.h"
#include "mat.h"

#define LOG_TAG "RobotVisionNCNN"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace robot_vision {

namespace {

int rotationDegToExifType(int rotation_deg) {
    const int norm = ((rotation_deg % 360) + 360) % 360;
    switch (norm) {
        case 90:
            return 6;  // ROTATE_90 clockwise
        case 180:
            return 3;  // ROTATE_180
        case 270:
            return 8;  // ROTATE_270 clockwise (90 CCW)
        default:
            return 1;  // ROTATE_0
    }
}

}  // namespace

YoloNcnn::~YoloNcnn() {
    net_.clear();
}

bool YoloNcnn::loadFromAssets(
    AAssetManager* mgr,
    const char* param_path,
    const char* bin_path,
    int input_size,
    int num_classes,
    int num_threads
) {
    if (!mgr || !param_path || !bin_path || input_size <= 0 || num_classes <= 0) {
        LOGE("Invalid arguments to loadFromAssets");
        return false;
    }

    loaded_ = false;
    net_.clear();

    // Honor 8X (Kirin 710): 4x Cortex-A73 big cores (ARMv8.0, no native FP16 arithmetic).
    // Pin inference to big cores for lowest jitter and best frame rate.
    ncnn::set_cpu_powersave(2);
    ncnn::set_omp_num_threads(num_threads > 0 ? num_threads : 4);

    blob_pool_allocator_.clear();
    workspace_pool_allocator_.clear();
    blob_pool_allocator_.set_size_compare_ratio(0.f);
    workspace_pool_allocator_.set_size_compare_ratio(0.f);

    net_.opt.num_threads = num_threads > 0 ? num_threads : 4;
    net_.opt.use_vulkan_compute = false;
    net_.opt.use_fp16_packed = false;
    net_.opt.use_fp16_storage = false;
    net_.opt.use_fp16_arithmetic = false;
    net_.opt.lightmode = true;
    net_.opt.blob_allocator = &blob_pool_allocator_;
    net_.opt.workspace_allocator = &workspace_pool_allocator_;

    const int rc_param = net_.load_param(mgr, param_path);
    if (rc_param != 0) {
        LOGE("Failed to load param '%s' (rc=%d)", param_path, rc_param);
        return false;
    }

    const int rc_model = net_.load_model(mgr, bin_path);
    if (rc_model != 0) {
        LOGE("Failed to load model '%s' (rc=%d)", bin_path, rc_model);
        net_.clear();
        return false;
    }

    input_size_ = input_size;
    num_classes_ = num_classes;
    num_threads_ = net_.opt.num_threads;
    loaded_ = true;

    LOGI("NCNN model loaded: param=%s bin=%s imgsz=%d classes=%d threads=%d",
         param_path, bin_path, input_size_, num_classes_, num_threads_);
    return true;
}

std::vector<DetBox> YoloNcnn::detectYuv420(
    const uint8_t* y_data, int y_size, int y_row_stride,
    const uint8_t* u_data, int u_size, int u_row_stride, int u_pixel_stride,
    const uint8_t* v_data, int v_size, int v_row_stride, int v_pixel_stride,
    int width, int height,
    int rotation_deg,
    float conf_thresh,
    float nms_thresh,
    const std::vector<int>& allowed_classes,
    int* out_upright_w,
    int* out_upright_h
) {
    if (!loaded_ || !y_data || !u_data || !v_data || width <= 0 || height <= 0) {
        return {};
    }

    const int y_plane_bytes = width * height;
    const int uv_plane_bytes = (width / 2) * (height / 2) * 2;
    const size_t nv21_bytes = static_cast<size_t>(y_plane_bytes + uv_plane_bytes);
    const size_t rgb_bytes = static_cast<size_t>(y_plane_bytes) * 3;

    if (nv21_buf_.size() < nv21_bytes) nv21_buf_.resize(nv21_bytes);
    if (rgb_buf_.size() < rgb_bytes) rgb_buf_.resize(rgb_bytes);

    // Pack Camera2 YUV_420_888 planes into tight NV21 (Y... V U V U...).
    // Copy Y row-by-row with bounds check against y_size.
    uint8_t* dst_y = nv21_buf_.data();
    for (int r = 0; r < height; ++r) {
        const int src_off = r * y_row_stride;
        if (src_off >= y_size) {
            std::memset(dst_y + r * width, 0, static_cast<size_t>(width));
            continue;
        }
        const int avail = std::min(width, y_size - src_off);
        std::memcpy(dst_y + r * width, y_data + src_off, static_cast<size_t>(avail));
        if (avail < width) {
            std::memset(dst_y + r * width + avail, 0, static_cast<size_t>(width - avail));
        }
    }

    // Android Camera2 U/V buffers are commonly 1 byte shorter than uv_row_stride * (height/2)
    // because the trailing stride padding byte after the final sample is omitted.
    // Bounds-check every V and U index before dereferencing.
    uint8_t* dst_vu = nv21_buf_.data() + y_plane_bytes;
    const int half_h = height / 2;
    const int half_w = width / 2;
    for (int r = 0; r < half_h; ++r) {
        const int v_row = r * v_row_stride;
        const int u_row = r * u_row_stride;
        for (int c = 0; c < half_w; ++c) {
            const int v_idx = v_row + c * v_pixel_stride;
            const int u_idx = u_row + c * u_pixel_stride;
            *dst_vu++ = (v_idx >= 0 && v_idx < v_size) ? v_data[v_idx] : 128;
            *dst_vu++ = (u_idx >= 0 && u_idx < u_size) ? u_data[u_idx] : 128;
        }
    }

    ncnn::yuv420sp2rgb(nv21_buf_.data(), width, height, rgb_buf_.data());

    const int exif_type = rotationDegToExifType(rotation_deg);
    const uint8_t* upright_rgb = rgb_buf_.data();
    int upright_w = width;
    int upright_h = height;

    if (exif_type != 1) {
        if (exif_type == 6 || exif_type == 8) {
            upright_w = height;
            upright_h = width;
        }
        if (rot_buf_.size() < rgb_bytes) rot_buf_.resize(rgb_bytes);
        ncnn::kanna_rotate_c3(rgb_buf_.data(), width, height, rot_buf_.data(), upright_w, upright_h, exif_type);
        upright_rgb = rot_buf_.data();
    }

    if (out_upright_w) *out_upright_w = upright_w;
    if (out_upright_h) *out_upright_h = upright_h;

    const LetterboxInfo lb = compute_letterbox(upright_w, upright_h, input_size_);

    ncnn::Mat in_resized = ncnn::Mat::from_pixels_resize(
        upright_rgb, ncnn::Mat::PIXEL_RGB,
        upright_w, upright_h,
        lb.resized_w, lb.resized_h
    );

    const int pad_right = lb.target_size - lb.resized_w - lb.pad_left;
    const int pad_bottom = lb.target_size - lb.resized_h - lb.pad_top;

    ncnn::Mat in_pad;
    ncnn::copy_make_border(
        in_resized, in_pad,
        lb.pad_top, pad_bottom,
        lb.pad_left, pad_right,
        ncnn::BORDER_CONSTANT, 114.0f
    );

    const float norm_vals[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
    in_pad.substract_mean_normalize(nullptr, norm_vals);

    ncnn::Extractor ex = net_.create_extractor();
    ex.input("in0", in_pad);

    ncnn::Mat out_raw;
    const int rc = ex.extract("out0", out_raw);
    if (rc != 0 || out_raw.empty()) {
        LOGE("Failed to extract 'out0' (rc=%d)", rc);
        return {};
    }

    // Ensure elempack == 1 so float layout is never NEON-packed.
    ncnn::Mat out_unpacked = out_raw;
    if (out_raw.elempack != 1) {
        ncnn::convert_packing(out_raw, out_unpacked, 1, net_.opt);
    }

    ncnn::Mat out_2d;
    if (out_unpacked.dims == 3 && out_unpacked.c == 1) {
        out_2d = out_unpacked.channel(0);
    } else if (out_unpacked.dims == 2) {
        out_2d = out_unpacked;
    } else {
        LOGE("Unexpected out0 dims=%d c=%d h=%d w=%d", out_unpacked.dims, out_unpacked.c, out_unpacked.h, out_unpacked.w);
        return {};
    }

    const int rows = out_2d.h;
    const int cols = out_2d.w;
    const size_t total = static_cast<size_t>(rows) * static_cast<size_t>(cols);

    // Copy row-by-row into a contiguous buffer to guarantee zero stride surprises.
    if (flat_out_buf_.size() < total) flat_out_buf_.resize(total);
    for (int r = 0; r < rows; ++r) {
        const float* row_ptr = out_2d.row(r);
        std::memcpy(flat_out_buf_.data() + static_cast<size_t>(r) * cols, row_ptr, static_cast<size_t>(cols) * sizeof(float));
    }

    return decode_yolo_output(
        flat_out_buf_.data(),
        rows,
        cols,
        num_classes_,
        conf_thresh,
        nms_thresh,
        lb,
        allowed_classes
    );
}

}  // namespace robot_vision
