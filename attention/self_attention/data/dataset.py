import tiktoken
import pandas as pd 
from pathlib import Path 

class Dataset():
    def __init__(self):
        pass

    def convert_sentence():
        encoding = tiktoken.get_encoding("gpt2")
        input_text = Path(__file__).parent/"input.txt"
        sentence = pd.read_csv(input_text, sep= '\t', header=None, names=['text'])
        sentence = sentence['text'].to_list()
        # Convert sentence into token_id 
        token_id = encoding.encode(sentence[0])

        return token_id

