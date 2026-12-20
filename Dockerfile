FROM python:3.12-slim
RUN pip install --no-cache-dir fairforth-align
WORKDIR /work
ENTRYPOINT ["fairforth-align"]
