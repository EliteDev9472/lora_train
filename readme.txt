sudo apt update
sudo apt install git python3 python-is-python3
git clone https://github.com/EliteDev9472/lora_train.git
sudo apt install python3.12-venv
cd lora_train
python -m venv venv
source venv/bin/activate
pip install torch transformers peft datasets accelerate bitsandbytes
