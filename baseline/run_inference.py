"""
inference_with_TTA.py를 수정 없이 실행하기 위한 wrapper 스크립트
ModelWrapper 클래스를 먼저 정의하여 torch.load가 찾을 수 있게 함
"""
import sys
import torch.nn as nn

# ModelWrapper 클래스 정의 (torch.load가 찾을 수 있도록)
class ModelWrapper(nn.Module):
    """model(x)["out"] 형식으로 출력하도록 래핑"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    
    def forward(self, x):
        out = self.model(x)
        if isinstance(out, tuple):
            out = out[0]
        return {"out": out}

# __main__ 모듈에 ModelWrapper 등록
import __main__
__main__.ModelWrapper = ModelWrapper

# 이제 inference_with_TTA.py 실행
if __name__ == "__main__":
    # sys.argv[0]을 유지하면서 inference_with_TTA.py 실행
    exec(open("inference_with_TTA.py").read())

