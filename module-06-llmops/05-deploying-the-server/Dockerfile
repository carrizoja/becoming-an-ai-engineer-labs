# Module 5's course server as a container. Build from the repository root:
#   docker build -f module-06-llmops/05-deploying-the-server/Dockerfile -t course-server:1.0.0 .
FROM python:3.12-slim

COPY module-06-llmops/05-deploying-the-server/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# A user without a login shell or root rights runs the server.
RUN useradd --create-home --shell /usr/sbin/nologin server
WORKDIR /app
COPY module-02-rag-vector-databases/rag module-02-rag-vector-databases/rag
COPY module-05-mcp/course_server.py module-05-mcp/bootstrap.py module-05-mcp/
COPY module-06-llmops/05-deploying-the-server/server.py module-06-llmops/05-deploying-the-server/healthcheck.py ./

ARG SERVER_VERSION=dev
ARG SEARCH_RESULTS=4
LABEL org.opencontainers.image.version=$SERVER_VERSION
ENV SERVER_VERSION=$SERVER_VERSION SEARCH_RESULTS=$SEARCH_RESULTS \
    TRANSPORT=streamable-http HOST=0.0.0.0 PORT=8765 LOG_LEVEL=INFO \
    PYTHONUNBUFFERED=1 LITELLM_LOG=ERROR

USER server
EXPOSE 8765
HEALTHCHECK --interval=5s --timeout=3s --start-period=60s --retries=3 CMD ["python", "healthcheck.py"]
# The exec form makes Python process 1, so it receives SIGTERM directly.
CMD ["python", "server.py"]
