# Task ranks for 102 model configurations

The [v68 ranking data](arxiv68/rankings.csv) cover the 103 historical configurations except DINOv3 ViT-B/16. Different feature interfaces can give the same backbone separate entries. The overall rank follows the average of the five task ranks. Ties retain their published rank. Rows follow the order used in the paper’s ranking plot.

[Back to the README](../README.md) · [Current figure guide](ARXIV_68.md) · [Package scope](SUBMISSION_SCOPE.md) · [Interactive rankings](https://gatheluck.github.io/VisionModelBaselines/leaderboard.html#leaderboard)

<details>
<summary>Earlier release: heatmap for 109 models</summary>

![Heatmap of all 109 models across the five tasks in three bands, in overall rank order.](figures/all-model-rankings.png)

</details>

| Model | Overall | ImageNet-1K | COCO | ADE20K | NYUv2 | SSv2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv3-7B | 1 | 1 | 5 | 1 | 17 | 5 |
| DINOv2 | 2 | 7 | 9 | 4 | 5 | 14 |
| SigLIP 2-G | 3 | 2 | 1 | 3 | 64 | 7 |
| Franca | 4 | 11 | 25 | 5 | 11 | 29 |
| V-JEPA 2.1 | 5 | 45 | 3 | 14 | 19 | 1 |
| ConvNeXt-L | 6 | 4 | 17 | 20 | 33 | 25 |
| CaiT | 7 | 9 | 22 | 9 | 21 | 45 |
| ConvNeXt V2 | 8 | 12 | 31 | 16 | 27 | 35 |
| CLIP | 9 | 17 | 7 | 6 | 86 | 9 |
| InternVideo2 | 10 | 31 | 2 | 2 | 24 | 73 |
| MambaVision | 11 | 10 | 41 | 18 | 45 | 22 |
| AIM | 12 | 22 | 12 | 11 | 12 | 85 |
| VMamba | 12 | 15 | 11 | 33 | 51 | 32 |
| VGGT-Ω | 14 | 52 | 6 | 51 | 3 | 31 |
| Swin-B | 15 | 8 | 37 | 19 | 49 | 36 |
| I-JEPA | 16 | 38 | 44 | 12 | 16 | 41 |
| ViT-L/16 | 16 | 35 | 13 | 39 | 37 | 27 |
| SwinV2-B | 18 | 6 | 49 | 22 | 40 | 37 |
| ConvNeXt | 19 | 19 | 54 | 30 | 32 | 20 |
| MAE | 20 | 51 | 16 | 8 | 10 | 71 |
| DUSt3R | 21 | 75 | 40 | 10 | 14 | 24 |
| Focal Transformer | 22 | 23 | 29 | 31 | 47 | 43 |
| π³ | 23 | 65 | 28 | 63 | 1 | 18 |
| ResNet-50 | 24 | 26 | 19 | 60 | 52 | 19 |
| ResNet-152 | 25 | 37 | 8 | 42 | 60 | 30 |
| SWAG | 26 | 34 | 21 | 37 | 37 | 50 |
| ViT-B/16 | 26 | 28 | 33 | 48 | 31 | 39 |
| MAGE | 28 | 33 | 23 | 7 | 57 | 63 |
| Swin V2 | 29 | 18 | 51 | 32 | 48 | 38 |
| MASt3R | 30 | 78 | 32 | 23 | 8 | 47 |
| ThinkingViT | 30 | 20 | 45 | 24 | 50 | 49 |
| T2T-ViT | 32 | 21 | 47 | 29 | 34 | 62 |
| SwAV | 32 | 44 | 71 | 34 | 21 | 23 |
| RAVLT-S | 34 | 5 | 81 | 25 | 57 | 26 |
| iBOT | 35 | 29 | 55 | 15 | 18 | 80 |
| Swin | 35 | 25 | 35 | 27 | 69 | 41 |
| ViT-H/14 | 37 | 13 | 69 | 74 | 20 | 28 |
| MoCo v3 | 38 | 36 | 53 | 13 | 26 | 78 |
| Wan2.2 | 39 | 76 | 4 | 40 | 77 | 10 |
| DINO | 39 | 49 | 62 | 21 | 21 | 54 |
| PVT | 41 | 32 | 67 | 26 | 40 | 46 |
| V-JEPA 2 | 42 | 66 | 10 | 38 | 96 | 3 |
| NASNet | 43 | 41 | 24 | 49 | 69 | 34 |
| SimCLRv2 | 43 | 55 | 77 | 44 | 28 | 13 |
| BYOL | 45 | 42 | 72 | 46 | 46 | 12 |
| LeJEPA | 46 | 61 | 63 | 17 | 25 | 57 |
| V-JEPA (ViT-H) | 46 | 85 | 57 | 28 | 13 | 40 |
| SimCLR | 48 | 57 | 82 | 43 | 29 | 17 |
| CvT | 49 | 14 | 59 | 35 | 36 | 87 |
| Barlow Twins | 50 | 59 | 75 | 53 | 29 | 16 |
| MaxViT | 51 | 30 | 43 | 41 | 42 | 83 |
| CoAtNet | 51 | 16 | 73 | 36 | 63 | 51 |
| EfficientNet | 53 | 43 | 39 | 47 | 67 | 47 |
| Déjà View | 54 | 80 | 38 | 66 | 6 | 55 |
| VGGT | 55 | 72 | 18 | 82 | 4 | 70 |
| SENet | 55 | 46 | 27 | 53 | 59 | 61 |
| LTX-2.3 | 57 | 82 | 15 | 62 | 80 | 8 |
| EfficientNetV2 | 58 | 3 | 70 | 64 | 67 | 44 |
| SENet-154 | 59 | 24 | 30 | 52 | 74 | 74 |
| Xception | 59 | 27 | 58 | 75 | 73 | 21 |
| ResNeXt | 61 | 53 | 20 | 61 | 69 | 56 |
| StreamVGGT | 62 | 74 | 26 | 85 | 2 | 76 |
| PoolFormer | 63 | 39 | 56 | 58 | 55 | 60 |
| MoCo v2 | 63 | 64 | 80 | 56 | 35 | 33 |
| V-JEPA (ViT-L) | 65 | 77 | 46 | 45 | 99 | 2 |
| V-DPM | 66 | 73 | 35 | 87 | 7 | 75 |
| ShuffleNet | 67 | 68 | 14 | 79 | 62 | 58 |
| MobileNet | 68 | 67 | 34 | 77 | 61 | 52 |
| DenseNet-161 | 69 | 48 | 50 | 59 | 75 | 65 |
| RegNet | 70 | 47 | 60 | 56 | 72 | 66 |
| CroCo | 71 | 79 | 66 | 91 | 15 | 53 |
| VGG | 72 | 63 | 42 | 65 | 55 | 86 |
| DenseNet-121 | 73 | 54 | 52 | 55 | 76 | 77 |
| DA3 | 74 | 89 | 76 | 67 | 9 | 79 |
| MobileNetV2 | 75 | 62 | 48 | 73 | 83 | 59 |
| SimSiam | 76 | 60 | 78 | 76 | 42 | 72 |
| GoogLeNet | 77 | 58 | 61 | 68 | 79 | 64 |
| AlayaWorld v1.1 | 78 | 101 | 90 | 71 | 64 | 6 |
| MSN | 79 | 40 | 64 | 84 | 78 | 69 |
| MnasNet | 80 | 56 | 65 | 69 | 82 | 67 |
| MoCo | 81 | 69 | 88 | 81 | 53 | 68 |
| Vid2World | 82 | 100 | 79 | 83 | 88 | 11 |
| SeLa | 83 | 70 | 86 | 72 | 44 | 90 |
| PIRL | 84 | 86 | 84 | 78 | 39 | 82 |
| VideoMAE | 85 | 88 | 83 | 94 | 102 | 4 |
| HunyuanVideo 1.5 | 86 | 92 | 93 | 86 | 97 | 15 |
| InstDisc | 87 | 87 | 87 | 80 | 54 | 81 |
| MLP-Mixer | 88 | 50 | 89 | 92 | 89 | 84 |
| SqueezeNet | 89 | 71 | 68 | 90 | 85 | 91 |
| AlexNet | 90 | 81 | 73 | 88 | 81 | 88 |
| CMC | 91 | 83 | 94 | 89 | 66 | 92 |
| DiT | 92 | 84 | 91 | 70 | 93 | 89 |
| FLUX.2 | 92 | 99 | 85 | 50 | 91 | 102 |
| Jigsaw++ | 94 | 91 | 96 | 94 | 87 | 94 |
| RotNet | 95 | 95 | 92 | 100 | 84 | 97 |
| JiT | 96 | 90 | 95 | 93 | 101 | 93 |
| Context Pred. | 97 | 94 | 98 | 97 | 89 | 95 |
| Split-Brain | 98 | 98 | 97 | 99 | 95 | 95 |
| Jigsaw | 99 | 93 | 99 | 101 | 92 | 100 |
| Colorization | 100 | 96 | 101 | 96 | 94 | 99 |
| Context Enc. | 101 | 97 | 102 | 98 | 98 | 98 |
| VAE | 102 | 102 | 100 | 102 | 100 | 100 |
