#pragma once

#include <android/asset_manager.h>
#include <cstdint>
#include <vector>

#include "net.h"
#include "yolo_postprocess.h"

namespace robot_vision {

class YoloNcnn {
public:
    YoloNcnn() = default;
    ~YoloNcnn();

    bool loadFromAssets(
        AAssetManager* mgr,
        const char* param_path,
        const char* bin_path,
        int input_size,
        int num_classes,
        int num_threads
    );

    bool isLoaded() const { return loaded_; }

    std::vector<DetBox> detectYuv420(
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
    );

private:
    ncnn::Net net_;
    ncnn::UnlockedPoolAllocator blob_pool_allocator_;
    ncnn::PoolAllocator workspace_pool_allocator_;

    int input_size_ = 320;
    int num_classes_ = 80;
    int num_threads_ = 4;
    bool loaded_ = false;

    // Reusable scratch buffers to eliminate per-frame heap allocations.
    std::vector<uint8_t> nv21_buf_;
    std::vector<uint8_t> rgb_buf_;
    std::vector<uint8_t> rot_buf_;
    std::vector<float> flat_out_buf_;
};

}  // namespace robot_vision
