# M3 validator sandbox image (SPEC S8.4). Base pinned by digest; the
# fixed validator command is the ENTRYPOINT (exec form: no shell).
FROM python@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/work

RUN pip install --no-cache-dir "numpy==2.5.5" "scipy==1.18.1" "h5py==3.16.0"

RUN useradd --create-home --uid 10001 validator
WORKDIR /work
COPY cfd_search/ /work/cfd_search/
COPY schemas/ /work/schemas/
RUN python -c "import cfd_search.ai.validator, cfd_search.runner"

USER 10001:10001
ENTRYPOINT ["python", "-m", "cfd_search.ai.validator"]
