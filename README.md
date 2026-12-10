# BERT movie Sentiment Classification
CYSE 499-AI

Abdullah Alasad

Prof. Zhuangdi Zhu

## Overview of the assignment:
For this assignment, I was instructed to create a movie classification model to classify movie reviews as either negative or positive with valus 0, 1 respectively. For my approach, I fine-tuned a BERT and DistilBERT from a checkpoint that is already fine-tuned on SST-2. Both models are found in hugging face and the references is under my stage1_notebook file. I ended up choosing BERT as my checkpoint model because it resulted in better results when validated against DestilBERT. Then I evaluated its saved checkpoint to the public test set under /data.

In part 2 I loaded the same submitted model and evaluated it on the hidden set using the same tokenization and prediction methods without retraining the data.


## Files

| File | Whats in it | 
| --- | --- |
| stage1_notebook.ipynb | Notebook for Development, explaination, validation, references, documentation, etc. Main file|
| stage2_notebook.ipynb | Part 2 hidden predictions, evaluation, comparison, relfection |
| model_checkpoint/ | My selected BERT model with the weights, config, tokenizer files, etc as requested |
| public_test_predictions.csv | The 400 predictions of my model, header is id, predicted_label as requested |
| hidden_test_predictions.csv | 600 hidden predictions of the model, head is id, predicted_label as requested | 
| hidden_test_evaluation.md | written evaluation of part 2, S1-S5 | 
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

### Part 1: Validation and public test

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

### Part 2: Hidden test

The same BERT checkpoint achieved 89.00% accuracy on the hidden test correctly classifying 534/600 reviews.

| Actual Label | Predicted negative | Predicted positive |
| --- | ---: | ---: |
| Negative | 256 | 44 |
| Positive | 22 | 278 |

### Comparison between Part 1 and Part 2

| How good it did | Stage1 | Stage2 |
| --- | --- | --- |
| Total Accuracy: | 92.25% | 89.00% |
| Negative correctly classified | 91.50% | 85.33% |
| Positive correctly classified | 93.00% | 92.67% |

The accuracy dropped 3.25 percentage points. Positive review performance stayed close, negative review performance dropped by 6.17 percentage points. Most of the mistakes were negative predicted as positive. My main conclusion is that it is because of the imbalanced training set as there was only 60 total negative reviews to train with. More details of my interpretations are in hidden_test_evaluation.md and stage2_notebook.ipynb.

# Setup

## 1. Download the project and install the packages

My development was on python 3.11 on a Windows device with an RTX 3070, i7-12700K, and 32GB of DDR4 RAM. The scripts select CUDA if available.

You need Git and Git LFS before cloning so that the weights are downloaded correctly.

Create a folder to put the project in and run, open powershell and run these commands replacing the path with your own:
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

## 4. Reproduce part 1 without retraining:
1. After opening Jupyter Notebook using the code above, open **"stage1_notebook.ipynb"**
2. Make sure the kernel selected in the top right is **"Python (Sentiment A2)"**
3. Scroll down to **"START HERE TO REPRODUCE THE PUBLIC TEST RESULTS"**
4. Run the cell thats under **"Evaluating against public_test.csv"**. This loads the saved model and tokenizer under model_checkpoint/. Note: you might get a warning saying:IProgress not found please update jupyter, this will not affect much **HOWEVER you might need to re-run the cell a second time.**
5. Run the following cell under **"Calculate Public Accuracy and show confusion matrix"** It displays the accuracy, confusion matrix, and example mistakes.
6. Check the generated "public_test_predictions.csv". It should have: 400 rows, 2 columns: id, predicted_label

Expected public accuracy: 92.25%

## 5. Reproduce Part 2 without retraining
1. Open **stage2_notebook.ipynb** in jupyter notebook
2. Make sure the kernel selected in the top right is **"Python (Sentiment A2)"**
3. Run the first code cell, it loads the submitted part 1 model_checkpoint and does the testing. Once again you might need to run it twice in a row 
4. Run the second code cell which displays the hidden accuracy, confusion matrix, and an example mistake
5. Check the generated "hidden_test_predictions.csv". It should have: 600 rows, 2 columns: id, predicted_label

Expected hidden accuracy: 89.00%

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

