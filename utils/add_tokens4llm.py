def addtokens(tokenizer, special_tokens_list, special_tokens):
    """
    Add special tokens to the tokenizer.
    """
    tokenizer.add_tokens(special_tokens_list, special_tokens=special_tokens)
    return tokenizer

def resize_token_embeddings(tokenizer, model):
    """
    Resize the token embeddings of the model.
    """
    model.resize_token_embeddings(len(tokenizer))
    return model
