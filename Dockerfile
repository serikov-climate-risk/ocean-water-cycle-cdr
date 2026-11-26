FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends g++ gfortran \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
COPY config ./config
COPY kernels ./kernels
COPY tests ./tests
RUN pip install --no-cache-dir -e ".[test,app]"

# data and results stay outside the image:
#   docker run -v "$PWD/data:/app/data" -v "$PWD/outputs:/app/outputs" owcc
CMD ["python", "-m", "owcc.run"]
