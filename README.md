# Handwritten Digit Strings with One Writer per String

Images of handwritten numbers of 3 to 8 digits, built from MNIST so that all the digits of an image were written by the same person. The training, validation and test sets have no writer in common.

We generated these images for the handwritten digit-string recognition task (Task 3) of our Deep Learning final project. We could not find an existing data set with variable-length strings, one writer per string, and the identity of that writer.

| Image | Label | Writer |
|---|---|---|
| <img src="mnist_sequences_v3/train/000002.png" height="64"> | `372` | 2284 |
| <img src="mnist_sequences_v3/train/000005.png" height="64"> | `0404` | 41 |
| <img src="mnist_sequences_v3/train/000000.png" height="64"> | `335790` | 2156 |
| <img src="mnist_sequences_v3/train/000007.png" height="64"> | `29352947` | 124 |

## Contents

| Folder | Training | Validation | Test | Writers (train / val / test) |
|---|---:|---:|---:|---|
| `mnist_sequences_v3` (main set) | 20,000 | 2,000 | 2,000 | 431 / 108 / 276 |
| `mnist_sequences_v3_60k_10k_10k` (larger version) | 60,000 | 10,000 | 10,000 | 431 / 108 / 297 |

The first 20,000 training, 2,000 validation and 2,000 test images of the larger version are exactly the images of the main set, with the same files and labels.

Our report uses the folders as follows:
- **Main set:** used throughout.
- **"60,000 training images":** all 60,000 training images of the larger version, with the validation and test images of the main set.
- **Learning curve:** the first 10,000, 20,000, 40,000 and 60,000 training images of the larger version, with all 10,000 validation and 10,000 test images.

Each folder contains:

- `train/`, `validation/`, `test/`: the images, named `000000.png`, `000001.png`, and so on. They are 8-bit greyscale PNG files, 32 pixels high and 28 to 256 pixels wide (25 to 256 in the larger version), with white digits on a black background as in MNIST.
- `train_labels.csv`, `validation_labels.csv`, `test_labels.csv`: one row per image, with the columns below.
- `writer_split.json`: the writer IDs of each set.
- `source_split_indices.npz`: the MNIST digits available to each set (47,790 training, 12,210 validation and 10,000 test digits).
- `generation_config.json`: the generation parameters, random seeds and summary statistics.

| Column | Meaning |
|---|---|
| `image_path` | path of the image inside the folder, e.g. `train/000000.png` |
| `label` | the digit string; read it as text so that leading zeros are kept (e.g. `094162`) |
| `length` | number of digits, 3 to 8 |
| `writer` | NIST writer ID from QMNIST: IDs from 2100 upwards are high-school students, lower IDs are US Census Bureau employees |
| `source` | indices of the MNIST digits used, from left to right: MNIST training images 0–59,999 for the training and validation strings, MNIST test images 0–9,999 for the test strings |

## How the images were generated

**Split by writer.** MNIST already separates the writers of its training and test subsets, so the test strings use only MNIST test digits. Of the writers of the MNIST training digits, 20% are used only for validation; they are chosen at random within each group of NIST forms. No writer appears in two sets.

**One image.**
1. Draw the length (3 to 8) and the digits uniformly at random.
2. Choose at random a writer with enough examples of these digits. A repeated digit uses different examples by that writer.
3. Draw a writing style once for the whole string: digit height 19 to 27 pixels, rotation up to ±7°, slant (shear) up to ±0.3 and spacing of −2 to +5 pixels. 25% of strings get a thicker stroke and 20% a thinner one.
4. Vary each digit only slightly: ±1 pixel in height, ±3° in rotation, ±0.05 in shear, and ±2 pixels in spacing and vertical position. The string thus looks like a number written by one person.
5. Crop each digit to its strokes and place the digits side by side with gaps of −3 to +6 pixels, so some digits touch or overlap slightly.

**Whole image.** Half of the images get a slight Gaussian blur (radius 0.3 to 0.8), and the ink intensity is scaled by a factor of 0.7 to 1.0. The few images wider than 256 pixels (64 of the 24,000 in the main set) are scaled down to fit.

**Random seeds.** The writer split uses seed 2030; the training, validation and test images use 2031, 2032 and 2033.

## Reading the data

```python
import pandas as pd
from PIL import Image

folder = "mnist_sequences_v3/"
labels = pd.read_csv(folder + "train_labels.csv", dtype={"label": str})
image = Image.open(folder + labels.image_path[0])   # label "335790"
```

To get all the images, clone the repository or use Code → Download ZIP. GitHub's file browser lists at most 1,000 files per folder, so not every image can be viewed online.

## Sources

- **MNIST:** Y. LeCun, L. Bottou, Y. Bengio and P. Haffner, "Gradient-based learning applied to document recognition," *Proceedings of the IEEE*, vol. 86, no. 11, pp. 2278–2324, 1998. We used the version supplied with Keras: https://keras.io/api/datasets/mnist/
- **QMNIST:** C. Yadav and L. Bottou, "Cold case: The lost MNIST digits," in *Advances in Neural Information Processing Systems 32*, 2019. The writer IDs come from its extended labels: https://github.com/facebookresearch/qmnist
