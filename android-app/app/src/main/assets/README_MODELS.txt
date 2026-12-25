Place your exported NCNN YOLO model files in this directory:
  - model.ncnn.param
  - model.ncnn.bin

Recommended automated setup (from the repository root):
  python tools/setup_android_deps.py --model yolo11n.pt --imgsz 320

Manual export command:
  pip install ultralytics ncnn
  yolo export model=yolo11n.pt format=ncnn imgsz=320 half=False
  Copy yolo11n_ncnn_model/model.ncnn.param and model.ncnn.bin here.
