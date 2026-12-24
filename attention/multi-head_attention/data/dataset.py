# Implementation of loding data, converting data into token_id's 
import tiktoken 
from pathlib import Path
import pandas as pd

class Dataset():
    def __init__(self):
        # Vocab_size (gpt2): 50,257
        self.tokenizer = tiktoken.get_encoding("gpt2")
    
    @staticmethod
    def prepare_data() -> list[str]:
        input_text = Path(__file__).parent/'input.txt'
        input = pd.read_csv(input_text, 
                            sep = '\t', 
                            header = None, 
                            names = ['text'], 
                            quoting= 3, 
                            skip_blank_lines = True)
        input = input['text'].to_list()

        return input


    def convert_data(self, input):

        # @ Converting data into token_id's 
        token_ids = self.tokenizer.encode(input)

        return token_ids
