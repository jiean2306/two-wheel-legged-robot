#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace robot_vision {

struct LetterboxInfo {
    int src_w = 0;
    int src_h = 0;
    int target_size = 320;
    int resized_w = 0;
    int resized_h = 0;
    int pad_left = 0;
    int pad_top = 0;
    float scale = 1.0f;
};

struct DetBox {
    int class_id = -1;
    float conf = 0.0f;
    // Normalized [0.0, 1.0] coordinates in upright source image space.
    float cx = 0.0f;
    float cy = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

inline LetterboxInfo compute_letterbox(int src_w, int src_h, int target_size) {
    LetterboxInfo lb;
    lb.src_w = src_w;
    lb.src_h = src_h;
    lb.target_size = target_size;

    if (src_w <= 0 || src_h <= 0 || target_size <= 0) {
        return lb;
    }

    const float scale_w = static_cast<float>(target_size) / static_cast<float>(src_w);
    const float scale_h = static_cast<float>(target_size) / static_cast<float>(src_h);
    lb.scale = std::min(scale_w, scale_h);

    lb.resized_w = std::max(1, std::min(target_size, static_cast<int>(std::round(src_w * lb.scale))));
    lb.resized_h = std::max(1, std::min(target_size, static_cast<int>(std::round(src_h * lb.scale))));

    lb.pad_left = (target_size - lb.resized_w) / 2;
    lb.pad_top = (target_size - lb.resized_h) / 2;
    return lb;
}

inline float compute_iou_xyxy(
    float ax1, float ay1, float ax2, float ay2,
    float bx1, float by1, float bx2, float by2
) {
    const float inter_x1 = std::max(ax1, bx1);
    const float inter_y1 = std::max(ay1, by1);
    const float inter_x2 = std::min(ax2, bx2);
    const float inter_y2 = std::min(ay2, by2);

    const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    const float inter_area = inter_w * inter_h;

    if (inter_area <= 0.0f) {
        return 0.0f;
    }

    const float area_a = std::max(0.0f, ax2 - ax1) * std::max(0.0f, ay2 - ay1);
    const float area_b = std::max(0.0f, bx2 - bx1) * std::max(0.0f, by2 - by1);
    const float union_area = area_a + area_b - inter_area;
    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

inline bool is_class_allowed(int class_id, const std::vector<int>& allowed_classes) {
    if (allowed_classes.empty()) {
        return true;
    }
    return std::find(allowed_classes.begin(), allowed_classes.end(), class_id) != allowed_classes.end();
}

/**
 * Decodes Ultralytics YOLOv8/YOLOv11 raw NCNN output tensor ("out0").
 *
 * Automatically handles both tensor layouts:
 *   - Standard PNNX/NCNN layout: rows == 4 + num_classes, cols == num_anchors
 *   - Transposed layout:         rows == num_anchors,     cols == 4 + num_classes
 *
 * Input box values are assumed to be pixel coordinates (cx, cy, w, h) in the
 * letterboxed target_size x target_size square input space.
 * Output DetBox coordinates are un-letterboxed, clamped, and normalized to [0, 1]
 * relative to (lb.src_w, lb.src_h).
 */
inline std::vector<DetBox> decode_yolo_output(
    const float* data,
    int rows,
    int cols,
    int num_classes,
    float conf_thresh,
    float nms_thresh,
    const LetterboxInfo& lb,
    const std::vector<int>& allowed_classes = {}
) {
    std::vector<DetBox> results;
    if (!data || rows <= 0 || cols <= 0 || num_classes <= 0 || lb.src_w <= 0 || lb.src_h <= 0 || lb.scale <= 0.0f) {
        return results;
    }

    const int num_attrs = 4 + num_classes;
    bool channels_first = false;
    int num_anchors = 0;

    if (rows == num_attrs) {
        // [4 + nc, num_anchors] — standard Ultralytics NCNN export
        channels_first = true;
        num_anchors = cols;
    } else if (cols == num_attrs) {
        // [num_anchors, 4 + nc] — transposed layout
        channels_first = false;
        num_anchors = rows;
    } else {
        return results;
    }

    struct RawCandidate {
        int class_id;
        float conf;
        float x1;
        float y1;
        float x2;
        float y2;
    };

    std::vector<RawCandidate> candidates;
    candidates.reserve(64);

    auto get_val = [data, cols, channels_first](int attr, int anchor) -> float {
        return channels_first ? data[attr * cols + anchor] : data[anchor * cols + attr];
    };

    const float src_wf = static_cast<float>(lb.src_w);
    const float src_hf = static_cast<float>(lb.src_h);
    const float pad_lf = static_cast<float>(lb.pad_left);
    const float pad_tf = static_cast<float>(lb.pad_top);
    const float inv_scale = 1.0f / lb.scale;

    for (int i = 0; i < num_anchors; ++i) {
        int best_cls = -1;
        float best_score = conf_thresh;

        for (int c = 0; c < num_classes; ++c) {
            const float score = get_val(4 + c, i);
            if (score > best_score) {
                best_score = score;
                best_cls = c;
            }
        }

        if (best_cls < 0 || !is_class_allowed(best_cls, allowed_classes)) {
            continue;
        }

        const float cx_lb = get_val(0, i);
        const float cy_lb = get_val(1, i);
        const float w_lb = get_val(2, i);
        const float h_lb = get_val(3, i);

        if (w_lb <= 0.0f || h_lb <= 0.0f) {
            continue;
        }

        // Convert from letterboxed input pixel space back to upright source image pixels.
        const float half_w = w_lb * 0.5f;
        const float half_h = h_lb * 0.5f;

        float x1 = (cx_lb - half_w - pad_lf) * inv_scale;
        float y1 = (cy_lb - half_h - pad_tf) * inv_scale;
        float x2 = (cx_lb + half_w - pad_lf) * inv_scale;
        float y2 = (cy_lb + half_h - pad_tf) * inv_scale;

        x1 = std::max(0.0f, std::min(src_wf, x1));
        y1 = std::max(0.0f, std::min(src_hf, y1));
        x2 = std::max(0.0f, std::min(src_wf, x2));
        y2 = std::max(0.0f, std::min(src_hf, y2));

        if (x2 <= x1 || y2 <= y1) {
            continue;
        }

        candidates.push_back({best_cls, best_score, x1, y1, x2, y2});
    }

    if (candidates.empty()) {
        return results;
    }

    std::sort(candidates.begin(), candidates.end(), [](const RawCandidate& a, const RawCandidate& b) {
        return a.conf > b.conf;
    });

    // Class-wise greedy IoU NMS.
    std::vector<uint8_t> suppressed(candidates.size(), 0);
    results.reserve(std::min<size_t>(candidates.size(), 100));

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) {
            continue;
        }
        const RawCandidate& a = candidates[i];

        DetBox box;
        box.class_id = a.class_id;
        box.conf = a.conf;
        box.cx = ((a.x1 + a.x2) * 0.5f) / src_wf;
        box.cy = ((a.y1 + a.y2) * 0.5f) / src_hf;
        box.w = (a.x2 - a.x1) / src_wf;
        box.h = (a.y2 - a.y1) / src_hf;
        results.push_back(box);

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j] || candidates[j].class_id != a.class_id) {
                continue;
            }
            const RawCandidate& b = candidates[j];
            if (compute_iou_xyxy(a.x1, a.y1, a.x2, a.y2, b.x1, b.y1, b.x2, b.y2) > nms_thresh) {
                suppressed[j] = 1;
            }
        }
    }

    return results;
}

}  // namespace robot_vision
