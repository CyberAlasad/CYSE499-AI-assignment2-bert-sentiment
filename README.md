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
| DistilBERT | 84.72 | 1 |

BERT ended up having a 92.25% accuracy on public_test.csv file. with this confusion matrix:

| Actual Label | Predicted negative | Predicted positive |
| --- | --- | --- |
| Negative | 183 | 17 |
| Positive | 14 | 186 |

BERT was selected using validation results before public evaluation. Additional experiments are discussed in the notebook.

# Setup

My development was on python 3.11 on a Windows device with an RTX 3070, i7-12700K, and 32GB of DDR4 RAM. The scripts select CUDA if available.

You need Git and Git LFS before cloning so that the weights are downloaded correctly.

Create a folder to put the project in and run:
```powershell
cd <YOUR LOCAL FOLDER LOCATION>
git lfs install
git clone https://github.com/CyberAlasad/CYSE499-AI-assignment2-bert-sentiment
cd CYSE499-AI-assignment2-bert-sentiment
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --user --name sentiment-a2 --display-name "Python (Sentiment A2)"
```

If you're using a GPU you need to install the CUDA-enabled PyTorch:
```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu126

# Testing:
.\.venv\Scripts\python.exe -c "import torch; print(torch.cuda.is_available())"
```

## how to reproduce it without retraining:
1. Open stage1_notebook.ipynb in VSCode and select the project environment or the Sentiment A2 kernel I installed right above.
2. Start a new Kernel and run the cell thats under "Evaluating against public_test.csv". This imports the dependencies and runs the model and tokenizer under model_checkpoint/
3. Run the following cell under "Calculate Public Accuracy and show confusion matrix" to score the predictions and you can see the mistakes.
4. Check the generated "public_test_predictions.csv". It should have: 400 rows, 2 columns: id, predicted_label


## To run it with jupyterlab:
```powershell
.\.venv\Scripts\python.exe -m jupyter lab
```
___

