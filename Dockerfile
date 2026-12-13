FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src/ src/
COPY configs/ configs/

RUN pip install --no-cache-dir -e .

RUN mkdir -p data/samples data/results data/provenance

EXPOSE 8501

ENTRYPOINT ["lbforge"]
CMD ["--help"]
