# Worker Runpod · DentalSegmentator (nnU-Net v2)
# Misma combinación que ya validaste en Colab: torch 2.11.0 + CUDA 12.8 + nnunetv2 2.8.1.
# Las ruedas de torch traen su propio runtime de CUDA: no hace falta una imagen base de NVIDIA,
# solo que el host tenga driver para CUDA 12.8 (se filtra en el endpoint, ver README).
FROM python:3.12-slim

ARG TORCH_VERSION=2.11.0
# torchvision va SIEMPRE emparejado con torch (2.11.0 <-> 0.26.0) y sale del mismo índice: si se
# cambia uno, se cambia el otro.
ARG TORCHVISION_VERSION=0.26.0
ARG TORCH_INDEX=https://download.pytorch.org/whl/cu128

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    nnUNet_raw=/models/nnunet/raw \
    nnUNet_preprocessed=/models/nnunet/preprocessed \
    nnUNet_results=/models/nnunet/results \
    DENTALSEG_MODEL_ROOT=/models/nnunet/results \
    TOTALSEG_HOME_DIR=/models/totalseg \
    TOTALSEG_WEIGHTS_PATH=/models/nnunet/results

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /models/nnunet/raw /models/nnunet/preprocessed /models/nnunet/results

WORKDIR /app

# 1) torch + torchvision (la capa más pesada, ~4 GB): va primero para que quede en caché entre builds.
#    torchvision se instala AQUÍ, del mismo índice que torch. Nadie lo pide en requirements.txt, pero
#    llega igual (nnunetv2 -> dynamic-network-architectures -> timm -> torchvision) y, si no está ya
#    puesto, pip lo trae de PyPI, compilado para otra versión de CUDA: su extensión nativa no carga y
#    TotalSegmentator falla con "operator torchvision::nms does not exist".
RUN pip install "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" --index-url "${TORCH_INDEX}"

# 2) resto de dependencias, y la comprobación de que no han cambiado ni torch ni torchvision: los dos
#    del mismo build de CUDA y con la extensión nativa de torchvision cargada (nms la ejercita).
COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -c "import torch, torchvision; from torchvision.ops import nms; \
        t, v = torch.__version__, torchvision.__version__; \
        assert t.partition('+')[2] == v.partition('+')[2], f'torch {t} y torchvision {v} no son del mismo build de CUDA'; \
        assert len(nms(torch.tensor([[0., 0., 1., 1.]]), torch.tensor([1.]), 0.5)) == 1; \
        print('torch', t, '| torchvision', v)"

# 3) pesos dentro de la imagen (~230 MB, con comprobación de md5)
COPY download_weights.py .
RUN python download_weights.py

# 3b) pesos de TotalSegmentator para la tarea "teeth" (dientes uno a uno): el modelo, el que recorta
#     la zona de los dientes y el que recorta el cráneo. Van en la misma carpeta que los de
#     DentalSegmentator (ver run_teeth en handler.py). Se apaga el envío de estadísticas de uso:
#     el worker no avisa a nadie de cada caso que procesa.
RUN totalseg_download_weights -t teeth \
    && python -c "from totalsegmentator.config import set_config_key; assert set_config_key('send_usage_stats', False)['send_usage_stats'] is False"

# 4) el handler, y una prueba de humo: carga el modelo en CPU. Si nnunetv2/torch/pesos no
#    encajan, el fallo aparece AQUÍ, en el build, y no en el primer job de pago. También importa lo
#    mismo que importa run_teeth antes de predecir, para que un fallo de importación salga aquí.
COPY handler.py .
RUN python -c "import handler; handler.get_predictor(); print(handler.teeth_models()); \
        import totalsegmentator.nnunet; from totalsegmentator.python_api import totalsegmentator"

CMD ["python", "-u", "handler.py"]
