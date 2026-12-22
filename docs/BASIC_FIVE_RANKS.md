# Task ranks for 112 model configurations

The [v54 ranking data](arxiv54/rankings.csv) cover the 113 historical configurations except DINOv3 ViT-B/16. Different feature interfaces can give the same backbone separate entries. The overall rank follows the average of the five task ranks. Ties retain their published rank. Rows follow the order used in the paper’s ranking plot.

[Back to the README](../README.md) · [Current figure guide](ARXIV_54.md) · [Package scope](SUBMISSION_SCOPE.md) · [Interactive rankings](https://gatheluck.github.io/VisionModelBaselines/leaderboard.html#leaderboard)

<details>
<summary>Earlier release: heatmap for 109 models</summary>

![Heatmap of all 109 models across the five tasks in three bands, in overall rank order.](figures/all-model-rankings.png)

</details>

| Model | Overall | ImageNet-1K | COCO | ADE20K | NYUv2 | SSv2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RAEv2 | 1 | 2 | 7 | 1 | 10 | 8 |
| DINOv3-7B | 2 | 1 | 6 | 11 | 21 | 5 |
| RAE | 3 | 4 | 11 | 2 | 20 | 11 |
| DINOv2 | 3 | 9 | 12 | 5 | 6 | 16 |
| Cosmos 3 Super | 5 | 13 | 1 | 7 | 44 | 7 |
| SigLIP 2-G | 6 | 3 | 2 | 4 | 70 | 9 |
| V-JEPA 2.1 | 7 | 47 | 4 | 17 | 23 | 1 |
| Franca | 8 | 14 | 25 | 8 | 13 | 34 |
| ConvNeXt-L | 9 | 5 | 19 | 24 | 38 | 28 |
| ConvNeXt V2 | 10 | 15 | 31 | 20 | 32 | 40 |
| CLIP | 11 | 19 | 9 | 9 | 94 | 10 |
| InternVideo2 | 12 | 33 | 3 | 3 | 28 | 77 |
| MambaVision | 13 | 12 | 41 | 22 | 51 | 25 |
| AIM | 14 | 24 | 14 | 15 | 14 | 89 |
| VGGT-Ω aggregator | 15 | 54 | 8 | 56 | 4 | 36 |
| VMamba | 16 | 18 | 13 | 38 | 57 | 37 |
| Swin-B | 17 | 10 | 37 | 23 | 55 | 41 |
| ConvNeXt | 18 | 21 | 54 | 34 | 37 | 22 |
| MAE | 19 | 53 | 18 | 12 | 12 | 75 |
| ViT-L/16 | 19 | 38 | 15 | 43 | 42 | 32 |
| SwinV2-B | 19 | 8 | 48 | 26 | 46 | 42 |
| I-JEPA | 22 | 56 | 48 | 18 | 28 | 23 |
| DUSt3R | 23 | 80 | 40 | 14 | 16 | 27 |
| π³ | 24 | 69 | 28 | 68 | 1 | 20 |
| VGGT-Ω scene | 25 | 72 | 21 | 6 | 3 | 88 |
| Focal Transformer | 25 | 25 | 29 | 35 | 53 | 48 |
| ResNet-50 | 27 | 28 | 21 | 65 | 58 | 21 |
| ViT-B/16 | 28 | 30 | 33 | 53 | 36 | 44 |
| ResNet-152 | 29 | 40 | 10 | 47 | 66 | 35 |
| MAGE | 30 | 35 | 24 | 10 | 63 | 67 |
| MASt3R | 31 | 83 | 32 | 27 | 9 | 51 |
| ThinkingViT | 32 | 22 | 44 | 28 | 56 | 53 |
| Swin V2 | 33 | 20 | 51 | 36 | 54 | 43 |
| T2T-ViT | 34 | 23 | 46 | 33 | 39 | 65 |
| SwAV | 34 | 46 | 70 | 39 | 25 | 26 |
| RAVLT-S | 36 | 6 | 80 | 29 | 63 | 31 |
| CaiT | 36 | 11 | 111 | 13 | 25 | 49 |
| iBOT | 38 | 31 | 55 | 19 | 22 | 84 |
| Swin | 39 | 27 | 35 | 31 | 75 | 46 |
| DINO | 40 | 52 | 58 | 25 | 25 | 57 |
| ViT-H/14 | 40 | 16 | 66 | 78 | 24 | 33 |
| MoCo v3 | 42 | 39 | 53 | 16 | 31 | 82 |
| PVT | 43 | 34 | 63 | 30 | 46 | 50 |
| Wan2.2 | 44 | 81 | 5 | 45 | 85 | 12 |
| BYOL | 45 | 44 | 71 | 51 | 52 | 14 |
| SimCLRv2 | 45 | 58 | 77 | 49 | 33 | 15 |
| LeJEPA | 47 | 64 | 59 | 21 | 30 | 60 |
| V-JEPA (ViT-H) | 48 | 92 | 56 | 32 | 15 | 45 |
| SimCLR | 49 | 61 | 81 | 48 | 34 | 19 |
| Barlow Twins | 50 | 62 | 74 | 58 | 34 | 18 |
| CvT | 51 | 17 | 57 | 40 | 41 | 92 |
| MaxViT | 52 | 32 | 43 | 46 | 48 | 87 |
| EfficientNet | 53 | 45 | 39 | 52 | 73 | 51 |
| Déjà View | 54 | 87 | 38 | 71 | 7 | 58 |
| SENet | 55 | 48 | 27 | 58 | 65 | 64 |
| VGGT | 56 | 77 | 20 | 89 | 5 | 74 |
| LTX-2.3 | 57 | 89 | 17 | 67 | 88 | 6 |
| SENet-154 | 58 | 26 | 30 | 57 | 81 | 78 |
| EfficientNetV2 | 59 | 6 | 67 | 69 | 86 | 47 |
| ResNeXt | 60 | 55 | 23 | 66 | 75 | 59 |
| StreamVGGT | 61 | 79 | 26 | 92 | 2 | 80 |
| SWAG | 62 | 37 | 107 | 41 | 42 | 54 |
| MonST3R | 63 | 85 | 68 | 82 | 18 | 29 |
| V-JEPA (ViT-L) | 64 | 82 | 45 | 50 | 105 | 2 |
| CoAtNet | 65 | 36 | 72 | 44 | 67 | 66 |
| MoCo v2 | 65 | 67 | 79 | 61 | 40 | 38 |
| D²USt3R | 65 | 84 | 69 | 84 | 18 | 30 |
| V-DPM | 68 | 78 | 35 | 94 | 8 | 79 |
| Xception | 69 | 29 | 88 | 79 | 79 | 24 |
| V-JEPA 2 | 70 | 70 | 86 | 42 | 101 | 3 |
| PoolFormer | 71 | 41 | 75 | 63 | 61 | 63 |
| ShuffleNet | 72 | 73 | 16 | 85 | 69 | 61 |
| MobileNet | 73 | 71 | 34 | 81 | 68 | 55 |
| NASNet | 74 | 43 | 103 | 54 | 75 | 39 |
| DenseNet-161 | 75 | 50 | 50 | 64 | 82 | 69 |
| CroCo | 76 | 86 | 62 | 98 | 17 | 56 |
| Qwen3-VL-8B | 77 | 51 | 89 | 37 | 74 | 73 |
| VGG | 78 | 66 | 42 | 70 | 61 | 91 |
| DenseNet-121 | 79 | 57 | 52 | 60 | 83 | 81 |
| DA3 | 80 | 96 | 76 | 72 | 11 | 83 |
| MobileNetV2 | 81 | 65 | 47 | 77 | 91 | 62 |
| SimSiam | 82 | 63 | 78 | 80 | 48 | 76 |
| MnasNet | 83 | 60 | 61 | 73 | 90 | 71 |
| RegNet | 83 | 49 | 97 | 61 | 78 | 70 |
| MoCo | 85 | 74 | 85 | 88 | 59 | 72 |
| SeLa | 85 | 75 | 83 | 76 | 50 | 94 |
| GoogLeNet | 87 | 68 | 64 | 86 | 94 | 68 |
| PIRL | 88 | 93 | 82 | 83 | 45 | 86 |
| MSN | 89 | 42 | 60 | 91 | 87 | 111 |
| Vid2World | 90 | 108 | 106 | 90 | 80 | 13 |
| HunyuanVideo 1.5 | 91 | 99 | 91 | 93 | 102 | 17 |
| VideoMAE | 92 | 95 | 93 | 102 | 112 | 4 |
| InstDisc | 93 | 94 | 84 | 87 | 60 | 85 |
| SqueezeNet | 94 | 76 | 65 | 97 | 93 | 95 |
| AlexNet | 95 | 88 | 72 | 95 | 89 | 93 |
| CMC | 96 | 90 | 92 | 96 | 72 | 96 |
| FLUX.2 | 97 | 106 | 100 | 55 | 84 | 107 |
| AlayaWorld v1.1 | 98 | 110 | 87 | 75 | 70 | 112 |
| MLP-Mixer | 99 | 59 | 109 | 100 | 99 | 90 |
| DiT | 100 | 91 | 94 | 74 | 98 | 102 |
| Jigsaw++ | 101 | 98 | 96 | 102 | 96 | 97 |
| RotNet | 102 | 102 | 90 | 107 | 92 | 99 |
| Context Pred. | 103 | 101 | 102 | 104 | 97 | 98 |
| JiT | 104 | 97 | 95 | 99 | 111 | 106 |
| Colorization | 105 | 104 | 98 | 105 | 103 | 100 |
| Split-Brain | 106 | 105 | 99 | 106 | 100 | 109 |
| NIN | 107 | 100 | 101 | 108 | 110 | 104 |
| iGPT | 108 | 109 | 109 | 101 | 106 | 105 |
| Context Enc. | 109 | 103 | 105 | 110 | 104 | 110 |
| Highway Networks | 110 | 107 | 112 | 109 | 108 | 100 |
| VAE | 111 | 112 | 104 | 111 | 109 | 103 |
| Jigsaw | 112 | 111 | 108 | 112 | 107 | 108 |
