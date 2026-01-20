# Copilot instructions for yolo26-rk3588-cpp

## Project snapshot
- This is a C++ YOLO26 demo for RK3588 using RKNN runtime and OpenCV. Models live in weights/ and are loaded at runtime.
- Primary entry points are the executables in [src/yolo26_img.cpp](src/yolo26_img.cpp), [src/yolo26_video.cpp](src/yolo26_video.cpp), and [src/yolo26_imgs.cpp](src/yolo26_imgs.cpp).

## Architecture and data flow
- `Yolo26` in [src/task/yolo26.cpp](src/task/yolo26.cpp) orchestrates the pipeline: preprocess → `NNEngine::Run()` → postprocess → optional draw.
- Engine abstraction lives in [src/engine/engine.h](src/engine/engine.h) with the RKNN implementation in [src/engine/rknn_engine.cpp](src/engine/rknn_engine.cpp). This wraps rknn_api for model load, input/output attrs, and inference.
- Preprocess utilities (letterbox + RGB resize) are in [src/process/preprocess.cpp](src/process/preprocess.cpp). Inputs are expected to be 3‑channel BGR and are converted to RGB before resize.
- Postprocess logic is in [src/process/postprocess.cpp](src/process/postprocess.cpp). It outputs a flat vector of floats in 6‑value chunks: class_id, score, xmin, ymin, xmax, ymax (normalized).
- `Yolo26::Postprocess()` handles two output layouts (6 heads or 1 head) and switches between float and int8 paths based on `want_float_`.

## Build and run
- Build uses CMake; see [CMakeLists.txt](CMakeLists.txt). Typical build: cmake -S . -B build && cmake --build build.
- Run example from [README.md](README.md): ./build/yolo26_img ./weights/yolo26s.int.rknn ./images/bus.jpg.
- RKNN runtime comes from librknn_api/aarch64/librknnrt.so and must match the driver version (README notes 2.3.2).

## Codebase conventions and patterns
- Logging uses macros in [src/utils/logging.h](src/utils/logging.h) with `g_log_level` controlling verbosity.
- Tensor shapes and conversions are centralized in [src/types/datatype.h](src/types/datatype.h) and [src/utils/engine_helper.h](src/utils/engine_helper.h). Use these helpers instead of manual rknn structs.
- When adding new models or output layouts, update `output_head_num_` handling and the matching postprocess function calls in `Yolo26::LoadModel()` and `Yolo26::Postprocess()`.
- Drawing overlays is isolated in [src/draw/cv_draw.cpp](src/draw/cv_draw.cpp) via `DrawDetections()`; inference code should return `Detection` objects only.

## Integration points
- External dependencies: OpenCV (found via find_package) and the RKNN SDK headers/libs in [librknn_api/](librknn_api/).
- The project targets RK3588 (aarch64); avoid assumptions about desktop GPU/CPU paths unless you update CMake and engine implementations.
