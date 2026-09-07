#!/bin/bash
set -e

echo "=== PyCUDA Kurulumu Baslatiliyor ==="

# 1. CUDA ve derleyici yollarini tanit
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
export CPATH=/usr/local/cuda/include:$CPATH
export LIBRARY_PATH=/usr/local/cuda/lib64:$LIBRARY_PATH
export CUDA_ROOT=/usr/local/cuda

# Kalici olmasi icin .bashrc dosyasina da ekle (eger onceden eklenmediyse)
if ! grep -q "/usr/local/cuda/bin" ~/.bashrc; then
    echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
    echo 'export CPATH=/usr/local/cuda/include:$CPATH' >> ~/.bashrc
    echo 'export LIBRARY_PATH=/usr/local/cuda/lib64:$LIBRARY_PATH' >> ~/.bashrc
    echo 'export CUDA_ROOT=/usr/local/cuda' >> ~/.bashrc
    echo "CUDA yollari ~/.bashrc dosyasina eklendi."
fi

# 2. PyCUDA kurulumu
echo "PyCUDA kuruluyor (mevcut numpy kullanilarak)..."
pip3 install --no-build-isolation pycuda

# 3. Test et
echo "=== Test Ediliyor ==="
python3 -c "import pycuda.driver as cuda; print('>>> PyCUDA basariyla calisiyor! <<<')"
