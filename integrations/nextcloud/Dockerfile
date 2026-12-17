# Build from the repository's root: docker build -f integrations/nextcloud/Dockerfile -t ghcr.io/shivemn/unleak-nextcloud:0.1.0 .
FROM python:3.12-slim
COPY integrations/nextcloud/requirements.txt /
RUN pip install --no-cache-dir -r /requirements.txt
COPY sdk/python /tmp/unleak-client
RUN pip install --no-cache-dir /tmp/unleak-client && rm -rf /tmp/unleak-client
COPY integrations/nextcloud/ex_app /ex_app
COPY integrations/nextcloud/img /ex_app/img
WORKDIR /ex_app/lib
USER 1000
ENTRYPOINT ["python3", "main.py"]
