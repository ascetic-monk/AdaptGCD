# Implementation of AdaptGCD

## Preparation

### Dependencies

The critical requirements for the project are `timm, torch, tqdm, easydict, scikit-learn, tensorboard`. The detailed version is list in the requirements.

```
pip install -r requirements.txt
```


### Datasets

We use fine-grained benchmarks in this paper, including:

* [The Semantic Shift Benchmark (SSB)](https://github.com/sgvaze/osr_closed_set_all_you_need#ssb) and [Herbarium19](https://www.kaggle.com/c/herbarium-2019-fgvc6)

We also use generic object recognition datasets, including:

* [CIFAR-10/100](https://pytorch.org/vision/stable/datasets.html) and [ImageNet-100/1K](https://image-net.org/download.php)

### Config

After downloading the datasets, please set paths to datasets and desired log directories in ```config.py```

For the detailed hyper-parameter setting, please verify the `scripts/run_${DATASET_NAME}.sh` for different datasets, the meaning of the hyper-parameters is given in the annotation in `train.py`.



## Running


### Scripts

**Train the model**:

We fold the training and testing process in the `train.py`. For simple usage, you can feel free to run the scripts using the predefined hyper-parameters below. The checkpoints and the final scores are recorded in `/dev_outputs/`.

```
bash scripts/run_${DATASET_NAME}.sh
```

**Test the model**:

After training, you can also set the 'model_path_load' as the path produced. Then run the script. 

```
bash scripts_test/run_${DATASET_NAME}.sh
```





## Acknowledgements


The codebase is largely built on this repo: https://github.com/sgvaze/generalized-category-discovery and https://github.com/CVMI-Lab/SimGCD.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
