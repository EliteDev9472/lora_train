from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="demonwizard0/affine-m-5",
    local_dir="./models/affine-m-5",
    repo_type="model",  # or "dataset", "space"
)