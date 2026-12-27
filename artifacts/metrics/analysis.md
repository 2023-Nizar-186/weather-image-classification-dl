### Pengaruh augmentasi (Macro F1, Test)

| Arsitektur | no_aug | with_aug | Selisih |
|---|---|---|---|
| custom_cnn | 0.7699 | 0.6951 | -0.0748 |
| resnet50 | 0.8935 | 0.9017 | +0.0082 |
| vgg16 | 0.8878 | 0.8879 | +0.0000 |
| inceptionv3 | 0.8836 | 0.8804 | -0.0032 |
| mobilenetv2 | 0.8808 | 0.8578 | -0.0230 |

- Augmentasi menaikkan Macro F1 pada **2 dari 5** arsitektur.
- Kelas tersulit: **glaze** (F1 0.732), termudah: **lightning** (F1 0.991).
- Kesalahan tersering: snow → rime (10x); rime → glaze (10x); glaze → rime (10x).
- Training tercepat: **mobilenetv2_no_aug** (252 dtk); model terkecil: **custom_cnn_no_aug** (5.3 MB).