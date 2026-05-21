from src.decorators  import agent

# ───────────────────────────────────────────────────────────
# 0. デモ用 Echo Agent を定義 (@agent でデコレート)
# ───────────────────────────────────────────────────────────
@agent
class Echo:
    def reply(self, msg): 
        return f"[{self.name}] → {msg}"
    
    def ping(self): 
        return f"{self.name} pong"