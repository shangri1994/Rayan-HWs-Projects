# Machine Learning & Deep Learning — Homework Portfolio

This repository contains three homework assignments completed for a **Machine Learning & Deep Learning** course. The notebooks cover classical machine learning, neural networks, computer vision, and generative models, with implementations and experiments using Python and PyTorch.

## Repository contents

| Assignment | Topics | Notebook |
|---|---|---|
| **Homework 1 — Introduction to Machine Learning** | Credit card fraud detection, imbalanced classification, model evaluation, and K-means image segmentation | [Open notebook](<HW1_Credit_Card_Fraud_Detection(1).ipynb>) |
| **Homework 2 — Neural Networks and Deep Learning** | Binary classification, regression, CNN-based image classification, and transfer learning with AlexNet | [Open notebook](<HW2_CNNs and Image Classification.ipynb>) |
| **Homework 3 — Variational Autoencoder and Stable Diffusion** | VAE implementation on MNIST, latent-space analysis, and text-conditioned image generation with Stable Diffusion | [Open notebook](<HW3_Variational_Autoencoder and Stable Diffusion.ipynb>) |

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

## Tools and libraries

The notebooks use the following libraries and frameworks (not every library is used in every assignment):

- **Python** and Jupyter Notebook / Google Colab
- **NumPy**, **Pandas**, **Matplotlib**, and **Seaborn**
- **scikit-learn**, **imbalanced-learn**, and **scikit-plot**
- **OpenCV** and **Pillow**
- **PyTorch** and **Torchvision**
- **tqdm** and **ipywidgets**
- **Hugging Face Transformers**, **Diffusers**, **Accelerate**, and **bitsandbytes**

## Getting started

1. Clone or download this repository.
2. Install Python and Jupyter Notebook, or open the notebooks in Google Colab.
3. Install the packages required by the notebook you intend to run. For example:

   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn scikit-plot opencv-python pillow tqdm ipywidgets
   ```

   Install **PyTorch** and **Torchvision** for your operating system and hardware using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).

   For the Stable Diffusion section, the notebook specifies:

   ```bash
   pip install transformers==4.40.0 diffusers==0.27.2 ftfy==6.2.0 accelerate datasets bitsandbytes
   ```

4. Open the relevant `.ipynb` file and run its cells in order.

## Datasets and execution notes

The notebooks do not bundle all required datasets or pretrained model weights. Prepare the relevant data before running the corresponding sections:

- **Homework 1:** provide the `creditcard.csv` transaction dataset and the elephant image used for K-means segmentation.
- **Homework 2:** provide the Cats and Dogs image dataset in the directory structure shown in the notebook, with `train/CAT`, `train/DOG`, `test/CAT`, and `test/DOG` folders.
- **Homework 3:** MNIST is downloaded by `torchvision.datasets.MNIST`. The Stable Diffusion section downloads pretrained model components from Hugging Face.

**Important:** Some notebook cells contain machine-specific Windows paths (for example, `H:\CATS_DOGS` and local paths for the fraud dataset and elephant image), as well as Google Colab-specific commands. Update those paths and environment-specific cells for your own machine before execution. A CUDA-capable GPU is recommended for the Stable Diffusion inference section; the notebook currently includes CUDA-specific tensor calls that may need adjustment for CPU-only execution.

## Purpose

These assignments document practical exercises in data exploration, supervised and unsupervised learning, neural-network optimization, computer vision, transfer learning, and generative modeling. They are intended as a learning portfolio rather than a production-ready software package.
