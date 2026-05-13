---
dataset_info:
  features:
  - name: messages
    list:
    - name: role
      dtype: string
    - name: content
      dtype: string
  - name: images
    list: image
  splits:
  - name: train
    num_bytes: 53508179.06
    num_examples: 28709
  download_size: 43096970
  dataset_size: 53508179.06
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
---
