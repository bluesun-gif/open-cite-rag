# ONNX Runtime CPU Quantization & Tracking Guide

## INT8 Dynamic vs Static Quantization
Exporting YOLOX-s from FP32 (34.4 MB) to INT8 quantized ONNX shrinks the model footprint to roughly 9.1 MB and accelerates x86 AVX2 CPU inference by 1.4x to 2.2x with minimal drop in person-detection recall. Dynamic quantization requires no calibration dataset, whereas static INT8 quantization calibrates activation ranges over 200 to 500 representative domain frames.

## ByteTrack Two-Stage Association
ByteTrack keeps low-confidence detections (scores between 0.15 and 0.45) instead of discarding them before tracking. Stage 1 matches active tracks against high-confidence boxes (`>= 0.45`) using Kalman-predicted IoU and the Hungarian algorithm; Stage 2 recovers unmatched active tracks against low-confidence detections to bridge brief occlusions without creating duplicate track IDs.

## Thread Pool Sizing
When deploying ONNX Runtime on shared multi-worker servers, cap `intra_op_num_threads` to the physical core count (for example, 4 threads on a 4-core / 8-thread CPU) to avoid OpenMP thread contention across concurrent worker processes.
