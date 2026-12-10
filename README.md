# BERT movie Sentiment Classification
CYSE 499-AI

Abdullah Alasad

Prof. Zhuangdi Zhu

## Overview of the assignment:
For this assignment, I was instructed to create a movie classification model to classify movie reviews as either negative or positive with valus 0, 1 respectively. For my approach, I fine-tuned a BERT and DistilBERT from a checkpoint that is already fine-tuned on SST-2. Both models are found in hugging face and the references is under my stage1_notebook file. I ended up choosing BERT as my checkpoint model because it resulted in better results when validated against DestilBERT. Then I evaluated its saved checkpoint to the public test set under /data.


## Files

| File | Whats in it | 
| --- | --- |
| stage1_notebook.ipynb | Notebook for Development, explaination, validation, references, documentation, etc. Main file|
| model_checkpoint/ | My selected BERT model with the weights, config, tokenizer files, etc as requested |
| public_test_predictions.csv | The 400 predictions of my model, header is id, predicted_label as requested |
| requirements.txt | python packages used |
| data/ | original data folder that includes train.csv and public_test.csv |

## Model:

The training had 180 positive and 60 negative reviews in the dataset. I split it 80-20 evenly keeping the same ratios.

Some important information:
- BERT checkpoint: https://huggingface.co/textattack/bert-base-uncased-SST-2
- DistilBERT checkpoint: https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english
- Optimizer: AdamW, LR: 1e-5, weight decay: 0.01
- Batch size: 4
- Training schedule: 2 epochs per model
- Class weights: 3:1 for negative and positive respectively
- Long reviews: first 255 and last 255 tokens
- Checkpoint: highest validation balanced accuracy after the training epoch.

## Results:

| Model | Validation Balanced Accuracy | Epoch # |
| --- | --- | --- |
| BERT | 97.22% | 1 |
| DistilBERT | 84.72% | 1 |

BERT ended up having a 92.25% accuracy on public_test.csv file. with this confusion matrix:

| Actual Label | Predicted negative | Predicted positive |
| --- | --- | --- |
| Negative | 183 | 17 |
| Positive | 14 | 186 |

BERT was selected using validation results before public evaluation. Additional experiments are discussed in the notebook.

# Setup

## 1. Download the project and install the packages

My development was on python 3.11 on a Windows device with an RTX 3070, i7-12700K, and 32GB of DDR4 RAM. The scripts select CUDA if available.

You need Git and Git LFS before cloning so that the weights are downloaded correctly.

Create a folder to put the project in and run:
```powershell
cd "C:\path\to\your\folder"
git lfs install
git clone https://github.com/CyberAlasad/CYSE499-AI-assignment2-bert-sentiment.git
cd CYSE499-AI-assignment2-bert-sentiment
git lfs pull

py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name sentiment-a2 --display-name "Python (Sentiment A2)"
```

## 2. Enable GPU support

If you're using a GPU you need to install the CUDA-enabled PyTorch:
```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126

# Testing if it sees the GPU
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```
You should see "True" if you are using a GPU, "False" if not.


## 3. Open it with jupyter notebook:

From the project folder run:

```powershell
.\.venv\Scripts\python.exe -m jupyter notebook
```

# 4. Reproduce it without retraining:
1. After opening Jupyter Notebook using the code above, open "stage1_notebook.ipynb
2. Make sure the kernel selected in the top right is Python (Sentiment A2)
3. Scroll down to "START HERE TO REPRODUCE THE PUBLIC TEST RESULTS"
4. Run the cell thats under "Evaluating against public_test.csv". This loads the saved model and tokenizer under model_checkpoint/. Note: you might get a warning saying:IProgress not found please update jupyter. This will not affect anything at all and you should wait for it to say "Saved 400 predictions"
5. Run the following cell under "Calculate Public Accuracy and show confusion matrix" It displays the accuracy, confusion matrix, and example mistakes.
6. Check the generated "public_test_predictions.csv". It should have: 400 rows, 2 columns: id, predicted_label


## Common Errors and fixes

### "No Module named pandas" when running "Evaluating against public_test.csv", or another missing package

- Ensure the Jupyter notebook is using "Python (Sentiment A2) Kernel from this projects .venv

If its still missing rerun:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```
Then restart the Kernel

### The saved model cannot be loaded

Run this command inside the cloned project folder to download the weights:
```powershell
git lfs pull
```
Then check that "model_checkpoint/" contains the weights, "config.json", and tokenizer files.

### CUDA availability prints False when you have a GPU
Check again that you installed the CUDA enabled PyTorch build using this command:
```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-deps torch==2.9.1+cu126 --index-url https://download.pytorch.org/whl/cu126

```
Restart the kernel after installation. If it still prints False, run nvidia-smi in PowerShell to check whether Windows detects your NVIDIA GPU and driver.

