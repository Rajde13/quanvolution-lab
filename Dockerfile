# API image, made for a Hugging Face Docker Space (runs as user 1000, listens on 7860).
#   docker build -t quanvlab-api .
#   docker run --rm -p 7860:7860 quanvlab-api
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv

RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app/lab

ENV UV_PROJECT_ENVIRONMENT=/home/app/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PATH=/home/app/venv/bin:$PATH \
    QUANVLAB_DATA=/home/app/data \
    PYTHONUNBUFFERED=1

# Dependencies first: this slow layer is rebuilt only when they change.
COPY --chown=app pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --extra api --no-install-project

COPY --chown=app src ./src
RUN uv sync --locked --no-dev --extra api

# Bake the datasets in, so the first visitor does not wait for a download.
RUN python -c "from quanvlab.data import DATASETS, load; [load(d, t) for d in DATASETS for t in (True, False)]"

# The Space sits behind one proxy, which appends the visitor's address to X-Forwarded-For.
ENV QUANVLAB_TRUSTED_PROXIES=1
# The free Space has 2 CPU cores. PyTorch may otherwise start one thread per core of the whole machine, which made the
# largest training job 6x slower (109 s instead of 18 s).
ENV OMP_NUM_THREADS=2
EXPOSE 7860
HEALTHCHECK --start-period=40s CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/health', timeout=4)"

# One worker on purpose: the job queue and the rate limits live in this process's memory.
CMD ["uvicorn", "quanvlab.api.app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
