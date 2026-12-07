# Module 6 spike: Module 5's course server in a container. Build from the repository root:
#   docker build -f module-06-llmops/spike-docker/Dockerfile -t course-server:spike .
FROM python:3.12-slim
RUN pip install --no-cache-dir mcp==1.30.0 chromadb==1.5.9 litellm==1.112.1 python-dotenv==1.2.4
WORKDIR /app
COPY module-02-rag-vector-databases/rag module-02-rag-vector-databases/rag
COPY module-05-mcp/course_server.py module-05-mcp/bootstrap.py module-05-mcp/
COPY module-06-llmops/spike-docker/docker_server.py .
ENV LITELLM_LOG=ERROR LOG_LEVEL=WARNING
EXPOSE 8765
CMD ["python", "docker_server.py"]
