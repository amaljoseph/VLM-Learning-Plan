import tiktoken

from SimpleTokenizerv2 import SimpleTokenizerv2

tokenizer = tiktoken.get_encoding('gpt2')

text = ( "Hello, do you like tea? <|endoftext|> In the sunlit terraces of someunknownPlace." )  
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"}) 
print(integers)

strings = tokenizer.decode(integers)
print(strings)

text = "Akwirw ier"
# tokenizer.
