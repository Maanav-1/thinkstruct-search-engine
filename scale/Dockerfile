# Containerised query service - the "query service" box in DESIGN.md.
#
#   docker build -f scale/Dockerfile -t patentsearch .
#   docker run -p 5000:5000 patentsearch
#
# The model is baked into the image rather than downloaded at boot, so a
# container that starts in an autoscaling group does not depend on HuggingFace
# being reachable, and cold start is bounded.
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HOME=/app/.hf

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
    CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY patentsearch/ patentsearch/
COPY web/ web/
COPY data/ data/

# Build the index at image build time so the container serves immediately.
RUN python -m patentsearch.cli build

EXPOSE 5000
CMD ["python", "-m", "patentsearch.api"]
