# Machine Learning & Deep Learning — Homework and Project Portfolio

This repository contains homework assignments and practical projects completed in machine learning, deep learning, and computer vision. The notebooks cover classical machine learning, neural networks, image classification, semantic segmentation, hierarchical robustness, and generative models, with implementations and experiments primarily using Python and PyTorch.

## Repository contents

| Assignment / project | Topics | Notebook |
|---|---|---|
| **Homework 1 — Introduction to Machine Learning** | Credit card fraud detection, imbalanced classification, model evaluation, and K-means image segmentation | [Open notebook](<HW1_Credit_Card_Fraud_Detection(1).ipynb>) |
| **Homework 2 — Neural Networks and Deep Learning** | Binary classification, regression, CNN-based image classification, and transfer learning with AlexNet | [Open notebook](<HW2_CNNs and Image Classification.ipynb>) |
| **Homework 3 — Variational Autoencoder and Stable Diffusion** | VAE implementation on MNIST, latent-space analysis, and text-conditioned image generation with Stable Diffusion | [Open notebook](<HW3_Variational_Autoencoder and Stable Diffusion.ipynb>) |
| **Project 1 — Noisy Birds Classification** | Four-class bird/toy-bird image classification, transfer learning with DenseNet121, label smoothing, and early stopping | [Open notebook](P1_Noisy_Birds_Classification.ipynb) |
| **Project 2 — Teeth Caries Segmentation** | Binary semantic segmentation of teeth CT scans, mask filtering, encoder–decoder CNN, and Dice-based evaluation | [Open notebook](P2_Teeth_Segmentation.ipynb) |
| **Project 3 — Hierarchical Group Robustness** | Level-2 classification on modified iNat2021 data, group-shift robustness, and a ResNet50 baseline | [Open notebook](P3_Hierarchical_Group_Robustness.ipynb) |

## Homework details

### 1. Introduction to Machine Learning

This notebook explores two applications of machine learning.

**Credit card fraud detection** uses a highly imbalanced transaction dataset containing 284,807 transactions, including 492 fraudulent transactions. The work includes:

- Exploratory data analysis, class-distribution visualization, feature distributions, and correlation analysis.
- A train/test split and feature scaling with `RobustScaler`.
- Class-imbalance handling with **SMOTE**.
- Comparison of **Logistic Regression** and **Support Vector Machine (SVM)** models.
- Evaluation using accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrices. The notebook computes ROC-AUC from predicted class labels rather than continuous probability or decision scores, so those ROC-AUC values should be interpreted with that implementation detail in mind.

The recorded test-set results are summarized below. The SMOTE rows use the resampled training data and the original, imbalanced test set.

| Model | Training data | Accuracy | Fraud precision | Fraud recall | Fraud F1-score |
|---|---|---:|---:|---:|---:|
| Logistic Regression | Scaled, not resampled | 99.926% | 87.629% | 62.500% | 72.961% |
| Logistic Regression | Scaled + SMOTE | 97.312% | 5.222% | 92.647% | 9.886% |
| SVM | Scaled, not resampled | 99.938% | 91.089% | 67.647% | 77.637% |
| SVM | Scaled + SMOTE | 98.278% | 7.511% | 86.765% | 13.825% |

These results illustrate why accuracy alone is not sufficient for fraud detection: resampling substantially increased fraud recall, but also produced many false positives and lower precision. The best trade-off depends on the application and the cost of missed fraud versus unnecessary alerts. Although K-fold cross-validation appears in the assignment instructions, an executed K-fold evaluation is not present in the saved notebook.

**K-means image segmentation** treats image pixels as color vectors, uses the elbow method to explore the number of clusters, identifies six dominant colors, and reconstructs a segmented version of an elephant image.

### 2. Neural Networks and Deep Learning

This notebook introduces neural-network training in PyTorch through several tasks:

- **Binary classification:** a feed-forward neural network trained on a synthetic two-class dataset generated with `make_blobs`.
- **Regression:** a neural network trained on synthetic data from `make_regression`, followed by an experiment with the nonlinear S-curve dataset from `make_s_curve`.
- **Image preprocessing:** inspection and transformation of cat and dog images, including resizing, cropping, flipping, rotation, tensor conversion, and normalization.
- **Custom CNN:** implementation of a convolutional neural network for two-class cat/dog classification.
- **Transfer learning:** use of pretrained **AlexNet**, freezing its feature-extraction layers, and replacing and training its classifier for cat/dog recognition.

Recorded results in the notebook include **97.33% accuracy** for the synthetic binary-classification example, **66.17% test accuracy** for the custom CNN, and **92.93% test accuracy** for the AlexNet transfer-learning experiment. These figures reflect the specific data subsets and training configurations used in the notebook (including a limited number of batches for the custom CNN); they are not intended as a controlled model benchmark.

### 3. Variational Autoencoder and Stable Diffusion

This notebook contains two generative-modeling exercises.

**Variational Autoencoder (VAE) on MNIST**

- Implements a convolutional encoder and decoder in PyTorch.
- Learns a **2-dimensional latent representation** using the reparameterization trick.
- Combines binary cross-entropy reconstruction loss with KL-divergence regularization.
- Trains for 30 epochs with a batch size of 128 and the Adam optimizer.
- Evaluates reconstruction loss and visualizes reconstructed digits, interpolations between latent representations, and samples across a 2D latent-space grid.

The notebook reports an average test reconstruction error of approximately **19,000.27** using its implemented loss calculation. This value is specific to the notebook's summed reconstruction-loss formulation and batch averaging.

**Stable Diffusion inference**

- Loads pretrained components from **Stable Diffusion v1.4** and the **CLIP ViT-L/14** text encoder.
- Converts positive and negative text prompts into embeddings.
- Iteratively denoises latent noise with a U-Net and a PNDM scheduler using classifier-free guidance.
- Decodes the final latent representation into a 512 × 512 image.
- Demonstrates text-to-image generation with prompts such as an astronaut riding a horse and a campfire painted in an oil-on-canvas style.

The Stable Diffusion section demonstrates **inference with pretrained models**; it does not fine-tune or train Stable Diffusion.

## Additional computer vision and robustness projects

### 4. Noisy Birds Classification

This project addresses a four-class image-classification task involving **budgie, canary, duckling, and rubber duck** images. The dataset also contains an unlabeled subset, and the notebook prepares separate labeled training, validation, and unlabeled data loaders.

**Implementation**

- Downloads the `RayanAi/Noisy_birds` dataset from Hugging Face.
- Implements a custom PyTorch `Dataset` class and creates a reproducible 60/40 split of the labeled examples.
- Uses a pretrained **DenseNet121** backbone with a custom classifier consisting of a 256-unit fully connected layer, ReLU, dropout, and a four-class output layer.
- Uses ImageNet-style channel normalization, **label smoothing** (`smoothing=0.1`), AdamW optimization, weight decay, and a cosine learning-rate scheduler.
- Includes a training loop with gradient clipping, validation-loss monitoring, early stopping, and training/validation loss plotting.

**Recorded validation result**

| Metric | Recorded value |
|---|---:|
| Validation accuracy | 53.33% |
| Weighted F1-score | 0.4319 |
| Early-stopping epoch | 14 |

These metrics are the values printed by the saved notebook run. The notebook creates an unlabeled-data loader, but the shown training loop does not consume that loader; therefore, the recorded experiment is supervised training on the labeled examples rather than a demonstrated semi-supervised experiment. The saved validation set is also relatively small, so the metrics should be interpreted accordingly.

### 5. Teeth Caries Segmentation

This project focuses on **binary semantic segmentation of carious regions in teeth CT scans**. Each grayscale scan is paired with a corresponding segmentation mask. The notebook downloads the `RayanAi/Main_teeth_dataset` dataset from Hugging Face and prepares image/mask pairs for training and evaluation.

**Implementation**

- Implements a custom `TeethSegmentationDataset` and an 80/20 train/test split.
- Applies joint image and mask transformations using **Albumentations**.
- Includes a mask-filtering step that separates examples according to the foreground-pixel ratio; masks with a foreground ratio of at least 0.45 are placed in the noisy subset.
- Implements a U-Net-style encoder–decoder CNN with convolutional blocks, max-pooling, bilinear upsampling, skip connections, and a one-channel output mask.
- Checks that the model preserves the required 512 × 512 spatial resolution.
- Uses a combined **Dice loss and binary cross-entropy with logits** objective, optimized with SGD and momentum, together with a `ReduceLROnPlateau` learning-rate scheduler.
- Evaluates segmentation with the Dice score and includes visualizations of the input image, ground-truth mask, and predicted mask.

The notebook defines the model, data pipeline, training loop, and Dice-based evaluation, but the uploaded notebook does **not** contain captured training outputs or a final Dice score. No quantitative segmentation result is reported here.

### 6. Hierarchical Group Robustness

This project studies **group shift in hierarchical image datasets** using a modified version of **iNat2021**. The goal is to train a level-2 classifier while measuring performance across the more granular level-7 species groups. The evaluation objective emphasizes the lowest-performing groups rather than only overall average accuracy.

**Problem setup**

- Uses the modified iNat training dataset downloaded from `RayanAi/inat_train_modified` on Hugging Face.
- Organizes class labels into a hierarchy and constructs a level-2 classification dataset.
- The notebook reports **99,970 training images** and 13 level-2 categories in its dataset inspection output.
- The intended evaluation uses a test set balanced across 10,000 level-7 species groups. It calculates accuracy for each group, selects the K groups with the lowest accuracy, and averages those values; K is specified by the assignment as a hidden value between 10% and 50% of the groups.

**Baseline implementation**

- Uses a prescribed **ResNet50** backbone with pretrained weights supplied by `RayanAi/resnet50-pretrained-inat`.
- Replaces the final fully connected layer with a level-2 classifier.
- Freezes the feature extractor and trains the classifier head using cross-entropy loss and SGD.
- Sets up a 20-epoch baseline training run and checkpoint saving.

The saved notebook output shows the beginning of the first training epoch, but does not include a completed run or final group-robustness evaluation. Consequently, no final accuracy or worst-group score is claimed in this README.

## Tools and libraries

The notebooks use the following libraries and frameworks (not every library is used in every assignment):

- **Python** and Jupyter Notebook / Google Colab
- **NumPy**, **Pandas**, **Matplotlib**, and **Seaborn**
- **scikit-learn**, **imbalanced-learn**, and **scikit-plot**
- **OpenCV** and **Pillow**
- **PyTorch** and **Torchvision**
- **Hugging Face Hub** for downloading datasets and pretrained weights
- **Albumentations** for image/mask augmentation and **MONAI** for Dice loss in the teeth-segmentation notebook
- **tqdm** and **ipywidgets**
- **Hugging Face Transformers**, **Diffusers**, **Accelerate**, and **bitsandbytes**

## Getting started

1. Clone or download this repository.
2. Install Python and Jupyter Notebook, or open the notebooks in Google Colab.
3. Install the packages required by the notebook you intend to run. For example:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn scikit-plot opencv-python pillow tqdm ipywidgets huggingface_hub albumentations monai
   ```

   Install **PyTorch** and **Torchvision** for your operating system and hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

   For the Stable Diffusion section, the notebook specifies:

   ```bash
   pip install transformers==4.40.0 diffusers==0.27.2 ftfy==6.2.0 accelerate datasets bitsandbytes
   ```

4. Open the relevant `.ipynb` file and run its cells in order. Some notebooks were developed for Google Colab and may need small environment-specific adjustments when run locally.

## Datasets and execution notes

The notebooks do not bundle all required datasets or pretrained model weights. Prepare the relevant data before running the corresponding sections:

- **Homework 1:** provide the `creditcard.csv` transaction dataset and the elephant image used for K-means segmentation.
- **Homework 2:** provide the Cats and Dogs image dataset in the directory structure shown in the notebook, with `train/CAT`, `train/DOG`, `test/CAT`, and `test/DOG` folders.
- **Homework 3:** MNIST is downloaded by `torchvision.datasets.MNIST`. The Stable Diffusion section downloads pretrained model components from Hugging Face.
- **Noisy Birds Classification:** downloads `RayanAi/Noisy_birds` from Hugging Face and expects the extracted dataset under `./Noisy_birds`.
- **Teeth Caries Segmentation:** downloads `RayanAi/Main_teeth_dataset` from Hugging Face. The notebook expects image and mask directories in the dataset layout used by its data-loading cells.
- **Hierarchical Group Robustness:** downloads the `inat_train_modified.tar.gz` archive from `RayanAi/inat_train_modified` and the pretrained `resnet50.pth` weights from `RayanAi/resnet50-pretrained-inat`.

**Environment notes:** Some cells contain machine-specific paths, Google Colab commands, or CUDA-specific calls. Update paths and environment-dependent commands before running locally. A CUDA-capable GPU is recommended for the Stable Diffusion inference and for practical training speed on the image-classification and segmentation projects. For public Hugging Face datasets and model files, authentication may be optional; follow Hugging Face's instructions if access requires a token.

## Purpose

These notebooks document practical exercises in data exploration, supervised and unsupervised learning, neural-network optimization, computer vision, transfer learning, semantic segmentation, robustness under distribution shift, and generative modeling. They are intended as a learning portfolio rather than a production-ready software package.
