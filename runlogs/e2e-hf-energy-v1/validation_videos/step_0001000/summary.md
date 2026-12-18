# Validation export — step 1000

32-window training protocol; 13 frames per window; checkpoint: `/data/jingrui.song/ZWX/facehint/ckpt/e2e-hf-energy-v1/step_0001000.pt`

| metric | FlashVSR+ | FaceHint | delta |
|---|---:|---:|---:|
| psnr | 27.979679 | 28.167727 | +0.188048 |
| face_psnr | 27.369744 | 27.897569 | +0.527825 |
| face_lpips | 0.091248 | 0.087975 | -0.003273 |
| id_gt | 0.704072 | 0.733156 | +0.029085 |
| hf_ratio | 0.773272 | 0.909962 | +0.136691 |
| t_err | 5.731502 | 5.563953 | -0.167549 |

gate: 0.025261; bg_delta: 0.745213
