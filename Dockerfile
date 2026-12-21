FROM python:3.10-slim-bookworm
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /code
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 fonts-liberation ca-certificates && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 && python -m pip install --no-cache-dir -r requirements.txt
COPY src src
COPY figures figures
COPY scripts scripts
COPY assets assets
COPY data/fig_packets data/fig_packets
COPY data/*.parquet data/bit_runs.csv data/
COPY checkpoints checkpoints
COPY results results
COPY *.md SHA256SUMS.txt LICENSE ./
RUN sha256sum --quiet -c SHA256SUMS.txt && python scripts/smoke_test.py
CMD ["python", "scripts/smoke_test.py"]
