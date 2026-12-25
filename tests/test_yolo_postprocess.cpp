#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../android-app/app/src/main/cpp/yolo_postprocess.h"

using namespace robot_vision;

namespace {

bool approx(float a, float b, float eps = 1e-3f) {
    return std::fabs(a - b) <= eps;
}

void test_letterbox() {
    // Landscape 640x480 -> 320x320: scale=0.5, resized=320x240, pad_left=0, pad_top=40
    LetterboxInfo lb_land = compute_letterbox(640, 480, 320);
    assert(approx(lb_land.scale, 0.5f));
    assert(lb_land.resized_w == 320 && lb_land.resized_h == 240);
    assert(lb_land.pad_left == 0 && lb_land.pad_top == 40);

    // Portrait 480x640 -> 320x320: scale=0.5, resized=240x320, pad_left=40, pad_top=0
    LetterboxInfo lb_port = compute_letterbox(480, 640, 320);
    assert(approx(lb_port.scale, 0.5f));
    assert(lb_port.resized_w == 240 && lb_port.resized_h == 320);
    assert(lb_port.pad_left == 40 && lb_port.pad_top == 0);

    // Square 320x320 -> 320x320: scale=1.0, no padding
    LetterboxInfo lb_sq = compute_letterbox(320, 320, 320);
    assert(approx(lb_sq.scale, 1.0f));
    assert(lb_sq.pad_left == 0 && lb_sq.pad_top == 0);
}

void test_decode_both_layouts_and_nms() {
    const int num_classes = 3;
    const int num_attrs = 4 + num_classes;
    const int num_anchors = 4;
    const LetterboxInfo lb = compute_letterbox(480, 640, 320);
    // In lb (480x640 -> 240x320, pad_left=40, pad_top=0, scale=0.5):
    // Center of upright image in lb pixels is (160, 160); size (120, 160) -> source (240, 320) -> norm (0.5, 0.5)
    // Anchor 0: class 0 conf 0.90 at center (160, 160, 120, 160)
    // Anchor 1: class 0 conf 0.70 heavily overlapping Anchor 0 (should be suppressed by NMS)
    // Anchor 2: class 1 conf 0.85 overlapping Anchor 0 (different class -> MUST be kept)
    // Anchor 3: class 2 conf 0.10 (below conf threshold -> dropped)

    // Standard layout: [num_attrs, num_anchors]
    std::vector<float> cf(static_cast<size_t>(num_attrs * num_anchors), 0.0f);
    auto set_cf = [&](int a, int i, float v) { cf[static_cast<size_t>(a * num_anchors + i)] = v; };
    set_cf(0, 0, 160.f); set_cf(1, 0, 160.f); set_cf(2, 0, 120.f); set_cf(3, 0, 160.f); set_cf(4 + 0, 0, 0.90f);
    set_cf(0, 1, 162.f); set_cf(1, 1, 158.f); set_cf(2, 1, 120.f); set_cf(3, 1, 160.f); set_cf(4 + 0, 1, 0.70f);
    set_cf(0, 2, 160.f); set_cf(1, 2, 160.f); set_cf(2, 2, 120.f); set_cf(3, 2, 160.f); set_cf(4 + 1, 2, 0.85f);
    set_cf(0, 3, 100.f); set_cf(1, 3, 100.f); set_cf(2, 3, 50.f);  set_cf(3, 3, 50.f);  set_cf(4 + 2, 3, 0.10f);

    auto res_cf = decode_yolo_output(cf.data(), num_attrs, num_anchors, num_classes, 0.30f, 0.45f, lb);
    assert(res_cf.size() == 2);
    assert(res_cf[0].class_id == 0 && approx(res_cf[0].conf, 0.90f));
    assert(approx(res_cf[0].cx, 0.5f) && approx(res_cf[0].cy, 0.5f));
    assert(approx(res_cf[0].w, 0.5f) && approx(res_cf[0].h, 0.5f));
    assert(res_cf[1].class_id == 1 && approx(res_cf[1].conf, 0.85f));

    // Transposed layout: [num_anchors, num_attrs]
    std::vector<float> tr(static_cast<size_t>(num_anchors * num_attrs), 0.0f);
    for (int a = 0; a < num_attrs; ++a) {
        for (int i = 0; i < num_anchors; ++i) {
            tr[static_cast<size_t>(i * num_attrs + a)] = cf[static_cast<size_t>(a * num_anchors + i)];
        }
    }

    auto res_tr = decode_yolo_output(tr.data(), num_anchors, num_attrs, num_classes, 0.30f, 0.45f, lb);
    assert(res_tr.size() == 2);
    assert(res_tr[0].class_id == 0 && approx(res_tr[0].cx, 0.5f) && approx(res_tr[0].cy, 0.5f));
    assert(res_tr[1].class_id == 1 && approx(res_tr[1].conf, 0.85f));

    // Class filter: only allow class 1
    auto res_filtered = decode_yolo_output(cf.data(), num_attrs, num_anchors, num_classes, 0.30f, 0.45f, lb, {1});
    assert(res_filtered.size() == 1);
    assert(res_filtered[0].class_id == 1);
}

}  // namespace

int main() {
    test_letterbox();
    test_decode_both_layouts_and_nms();
    std::cout << "All yolo_postprocess.h tests PASSED." << std::endl;
    return 0;
}
