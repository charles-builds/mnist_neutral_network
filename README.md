# MNIST Handwritten Digit Recognizer

A neural network built from scratch using PyTorch.
Recognizes handwritten digits (0-9) with 96% accuracy.

## What it does
- Trains on 60,000 handwritten digit images
- Tests on 10,000 new images it has never seen
- Achieves 96.34% accuracy

## How to run
pip install torch torchvision
python train.py

## Results
| Epoch | Loss |
|-------|------|
| 1 | 0.3981 |
| 2 | 0.1938 |
| 3 | 0.1424 |
| 4 | 0.1131 |
| 5 | 0.0980 |

Final Accuracy: 96.34%

## What I learned
- How to build a neural network in PyTorch
- How data flows through layers
- How a network learns from its mistakes

## Built With
- Python
- PyTorch
- MNIST Dataset

