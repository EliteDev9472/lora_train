from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Nagata99999/Affine-99999",
    local_dir="./models/Affine-99999",
    repo_type="model",  # or "dataset", "space"
)