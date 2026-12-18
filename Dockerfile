# The web demo on port 7860, as a Hugging Face Docker Space expects it. CPU only.
#   docker build -t latentzip . && docker run --rm -p 7860:7860 latentzip
FROM python:3.11-slim

# g++ builds the range coder, curl fetches the test photos
RUN apt-get update && apt-get install -y --no-install-recommends g++ curl && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home --uid 1000 user
WORKDIR /app
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

RUN mkdir -p data/kodak && for i in $(seq -w 1 24); do \
      curl -sSf --retry 3 -o data/kodak/kodim$i.png https://r0k.us/graphics/kodak/kodak/kodim$i.png || exit 1; done

COPY . .
RUN pip install --no-cache-dir -e ".[demo]" && chown -R user /app

USER user
# weights: from release/ if it was there when building, else from the GitHub release
RUN python -c "from latentzip.weights import QUALITIES, load_weights; [load_weights(q) for q in QUALITIES]"
EXPOSE 7860
CMD ["python", "demo/server.py", "--host", "0.0.0.0", "--port", "7860"]
