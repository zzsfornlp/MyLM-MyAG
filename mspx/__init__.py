#

# The Mingled Structured Prediction v5 (zmspx where x=5)
# author: zzs
# time(v1): 2018.02 - 2020.06
# time(v2): 2020.06 - 2022.04
# time(v3): 2022.04 - 2023.07
# time(v4): 2023.07 - 2025.07
# time(v5): 2025.07 - now  // note: mainly with mspx.utils

# new env
# --
"""
# new one (s26)
conda create -n s26 python=3.12
pip install torch==2.6.0
pip install numpy pandas transformers accelerate
pip install vllm
# -----
# env:
conda create -n s23 python=3.10
pip install torch==2.0.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install -U git+https://github.com/huggingface/transformers
pip install -U git+https://github.com/huggingface/peft
pip install numpy scipy cython pybind11 pandas pip nltk stanza scikit-learn sentencepiece
pip install datasets accelerate evaluate
# pip install bitsandbytes
# --
# env-v2:
conda create -n s23 python=3.10
pip install torch==2.0.0 --extra-index-url https://download.pytorch.org/whl/cu113
pip install transformers==4.33.2
pip install numpy scipy cython pybind11 pandas pip nltk stanza scikit-learn sentencepiece
pip install datasets accelerate evaluate
pip install deepspeed
# --
# env-v24
conda create -n s24 python=3.10
pip install torch==2.1.2 --extra-index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.33.2 tokenizers==0.13.3 datasets==2.16.1 accelerate==0.26.1 evaluate==0.4.1
pip install numpy scipy cython pybind11 pandas pip nltk stanza scikit-learn sentencepiece
pip install deepspeed
# --
# env-v24p
conda create -n s24p python=3.10
pip install torch==2.2.2 --extra-index-url https://download.pytorch.org/whl/cu118
pip install numpy scipy cython pybind11 pandas pip nltk stanza scikit-learn sentencepiece deepspeed matplotlib
pip install pyarrow==15.0.0 lm-eval==0.4.1
pip install transformers==4.40.0 tokenizers datasets accelerate evaluate
pip install flash-attn --no-build-isolation
# --
# env-v24p-updated
pip install torch==2.4.0 transformers==4.44.0 pandas --extra-index-url https://download.pytorch.org/whl/cu118
pip install flash-attn --no-build-isolation
# for triton
pip install nvidia-cuda-nvcc-cu11
# TRITON_PTXAS_PATH=/root/.conda/envs/myenv/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin/ptxas python3 ...
# or simply: cp /usr/local/cuda/bin/ptxas /root/.conda/envs/myenv_vllm/lib/python3.10/site-packages/triton/backends/nvidia/bin/
# --
pip list | grep cuda
wget https://developer.download.nvidia.com/compute/cuda/11.7.1/local_installers/cuda_11.7.1_515.65.01_linux.run
# wget https://developer.download.nvidia.com/compute/cuda/12.2.0/local_installers/cuda_12.2.0_535.54.03_linux.run
bash ./cuda_11.7.1_515.65.01_linux.run --silent --toolkit --installpath=`pwd`/cuda
export LD_LIBRARY_PATH="`pwd`/cuda/lib64/:$LD_LIBRARY_PATH"
export PATH="`pwd`/cuda/bin/:$PATH"
git clone https://github.com/TimDettmers/bitsandbytes
cd bitsandbytes
CUDA_HOME=../cuda/ CUDA_VERSION=117 make cuda11x
CUDA_VERSION=117 python setup.py install
# --
# (if gcc version is too low)
if false; then
#gcc
wget https://mirrorservice.org/sites/sourceware.org/pub/gcc/releases/gcc-7.5.0/gcc-7.5.0.tar.gz
tar -zxvf gcc-7.5.0.tar.gz
cd gcc-7.5.0
./contrib/download_prerequisites
cd ..
mkdir objdir
cd objdir
$PWD/../gcc-7.5.0/configure --prefix=/home/zhisongz/t6/gcc-7.5.0 --enable-languages=c,c++,fortran,go --disable-multilib
make
make install
# --
git clone https://github.com/NVIDIA/apex
cd apex; git checkout ebcd7f084bba96bdb0c3fdf396c3c6b02e745042; CUDA_HOME=`pwd`/../cuda PATH="/home/zhisongz/t6/gcc-7.5.0/bin:$PATH" LD_LIBRARY_PATH=/home/zhisongz/t6/gcc-7.5.0/libexec/gcc/x86_64-pc-linux-gnu/7.5.0 pip install -v --disable-pip-version-check --no-cache-dir --global-option="--cpp_ext" --global-option="--cuda_ext" ./; cd ..
# --
fi
# --
# other installs
# installing
conda create -n myenv python=3.10
conda activate myenv
pip download torch==2.2.2 --index-url https://download.pytorch.org/whl/cu118
pip install ../models/torch220_cu118/torch-2.2.0*.whl
# removing
conda deactivate
conda remove --name myenv --all

"""
# --

VERSION_MAJOR = 0
VERSION_MINOR = 5
VERSION_PATCH = 0
VERSION_STATUS = "dev"

def version(level=3):
    return (VERSION_MAJOR, VERSION_MINOR, VERSION_PATCH, VERSION_STATUS)[:level]

def msp_which_x():
    return VERSION_MINOR

__version__ = ".".join(str(z) for z in version())
