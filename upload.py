
from huggingface_hub import HfApi

api = HfApi()
api.upload_folder(
    folder_path="./merged_model",            # your local folder
    repo_id="affineawe/affine-succ-2",  # change to your HF username
    token=""
)