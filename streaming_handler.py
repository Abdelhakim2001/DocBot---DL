from langchain.callbacks.base import BaseCallbackHandler

class StreamingHandler(BaseCallbackHandler):
    def __init__(self, send_token_fn):
        self.send_token_fn = send_token_fn

    def on_llm_new_token(self, token: str, **kwargs):
        self.send_token_fn(token)
