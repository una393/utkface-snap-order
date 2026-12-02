# Quantization ablation (PyTorch simulation)

Percentile: 100.0; same checkpoints, 100 calibration images and 200 test images as the vendor chain.

| model | FP32 | W | W+A | W+A+LUT | vendor FP32 |
|---|---|---|---|---|---|
| relu_qat N=1 | 0.0752 | 0.0752 | 0.0761 | 0.0769 | 0.0756 |
| relu_qat N=20 | 0.0595 | 0.0590 | 0.0632 | 0.0639 | 0.0605 |
| projection off | 0.0538 | 0.0543 | 0.0584 | 0.0586 | - |

Paired deltas vs FP32 (95 % CI over the 200 images):
- relu_qat N=1 W: -0.000000 [-0.000001, +0.000000]
- relu_qat N=1 W+A: +0.000948 [-0.001327, +0.003223]
- relu_qat N=1 W+A+LUT: +0.001745 [-0.000932, +0.004422]
- relu_qat N=20 W: -0.000475 [-0.001003, +0.000052]
- relu_qat N=20 W+A: +0.003681 [+0.001333, +0.006028]
- relu_qat N=20 W+A+LUT: +0.004360 [+0.001406, +0.007315]
- projection off W: +0.000554 [-0.000623, +0.001730]
- projection off W+A: +0.004575 [+0.001830, +0.007319]
- projection off W+A+LUT: +0.004867 [+0.001732, +0.008002]
