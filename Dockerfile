FROM python:3.12-slim
RUN apt update \
  && apt install -y --no-install-recommends \
  python3-pip \
  git
COPY . .
RUN pip install -U pip --no-cache \
  && pip install . --no-cache \
    --extra-index-url https://download.pytorch.org/whl/cu126 \
  && pip cache purge
CMD ["python3", "-m", "silero_api_server"]
