## Dataset

The directory structure of the dataset is as follows:

```bash
$DATA_DIR/                          # dataset directory
├── train/                          # train images 
│   ├── targetImg/                  # target images
│   ├── priorImg/                   # prior images
│   ├── maskImg/                    # mask images (optional)
|   ├── labelPar.txt                # label parameters (# file name, # parameters)
|   └── Pars.txt                    # parameters name (# ID, # parameters' name)
└── test/                           # test images
    ├── targetImg/                  # target images
    ├── priorImg/                   # prior images
    ├── maskImg/                    # mask images (optional)
    ├── labelPar.txt                # label parameters (# file name, # parameters)
    └── Pars.txt                    # parameters name (# ID, # parameters' name)
```

We have organized and used some public datasets, which we roughly divide into three categories: DMR(density map regression), TFR(target feature regression), and IPR(image parameter regression), including:


| Class | Task                     | Dataset                                                                                                                                                                                                                    | Train | Test |
| ----- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----- | ---- |
| DMR   | Crowd Count              | [ShanghaiTech_Dense](https://www.kaggle.com/datasets/xyyu18/shanghaitech-crowd-counting-dataset?resource=download),[Processed Data](https://drive.google.com/drive/folders/1aY6CdmIm7IaH2P9VX0BLZ8z70-1gAQIR?usp=sharing)  | 300   | 182  |
| DMR   | Crowd Count              | [ShanghaiTech_Sparse](https://www.kaggle.com/datasets/xyyu18/shanghaitech-crowd-counting-dataset?resource=download),[Processed Data](https://drive.google.com/drive/folders/1ZPXhYrf39-nFmxzHCQ9KXlS1xXb1ZL6f?usp=sharing) | 400   | 316  |
| DMR   | Cell Count               | [MoNuSeg](https://monuseg.grand-challenge.org/Home/),[Processed Data](https://drive.google.com/drive/folders/1sl6UW3s-NHbdgaCGRaarg0GhLmcX8ohj?usp=sharing)                                                                | 740   | 280  |
| DMR   | Cell Count               | [TXL-PBC](https://github.com/lugan113/TXL-PBC_Dataset?tab=readme-ov-file),[Processed Data](https://drive.google.com/drive/folders/1FUI3PWh5hSiU9B4mlB6Hm06ol2_F_MtC?usp=sharing)                                           | 849   | 123  |
| TFR   | Bone Age Regress         | [RSNA_PBAC](https://www.rsna.org/artificial-intelligence/ai-image-challenge/RSNA-Pediatric-Bone-Age-Challenge-2017),[Processed Data](https://drive.google.com/drive/folders/1IzvnPsyndOQqDJ20OJjpVDs_NxPxSNug?usp=sharing) | 10552 | 1163 |
| TFR   | Age Regress              | [IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/),[Processed Data](https://drive.google.com/drive/folders/1XZezgOkyZ1bqXKm_p6_bO1uoAFQKW9-2?usp=sharing)                                                   | 29633 | 7458 |
| TFR   | Microbial Esetimate      | [microCO-24k*](https://drive.google.com/drive/folders/12AJtgG75jgqjqwdcL3F5X_phksb1838X?usp=sharing)                                                                                                                       | 18921 | 4738 |
| IPR   | Image Quality Assessment | [KonIQ-10k](https://database.mmsp-kn.de/koniq-10k-database.html),[Processed Data](https://drive.google.com/drive/folders/10Ho-Qwz8foc77GvekO8XjtXDkWm7WmOX?usp=sharing)                                                    | 8061  | 2012 |
| IPR   | Image Quality Assessment | [KADID-10k](https://database.mmsp-kn.de/kadid-10k-database.html),[Processed Data](https://drive.google.com/drive/folders/1XtafrWtsqD-olJdgR7nOAln_Qd5WI14Z?usp=drive_link)                                                 | 8089  | 1984 |


The microCO-24k* dataset is our self-built dataset, containing microbial droplets of varying concentrations under different imaging conditions in microfluidic channels. Links to other preprocessed public datasets can be found in the `Processed Data` section.The paths of all datasets are stored in `dataset/dataset_path.yaml` for data reading.

Some public datasets (including `ShanghaiTech_Sparse`, `TXL-PBC`, `RSNA_PBAC`, and `IMDB-WIKI`) require processing with [LLM](https://help.aliyun.com/zh/model-studio/image-edit-guide/?spm=a2c4g.11186623.0.i44) to obtain priorImg. This processing is implemented in `preprocess.py`,Its parameters are configured in `config.yaml`, including：

- api_key: your [API Key](https://help.aliyun.com/zh/model-studio/first-api-call-to-qwen?spm=a2c4g.11186623.help-menu-2400256.d_0_0_1.705e2e1bHivCbN).
- image_path: image path to be processed(The images to be processed will be stitched together and stored in this path for processing, with the default value being`prior/processing_image.jpg`).
- batch_length: number of sub-images per side for single image processing(`1`,`2`,`4`,`5`). Due to the limitations of the LLM, the maximum output image size is 1280 * 1280. Therefore, it is recommended that the number of sub-images per side does not exceed `5` to ensure each sub-image is at least 256 * 256 in size.
- dataset: preprocessed dataset (`IMDB_WIKI_train`,`IMDB_WIKI_test`,`RSNA_PBAC_train`,`RSNA_PBAC_test`,`ShanghaiTech_Sparse_train`,`ShanghaiTech_Sparse_test`,`TXL_PBC_train`,`TXL_PBC_test`).
- prompt_path: prompt path to be used.
- dir_target: target directory for processed images(Please point to `targetImg/` according to the above dataset structure. The preprocessed images will be stored under `priorImg/` with the same filenames. The existing images in `priorImg/` will not be included in the preprocessing).

