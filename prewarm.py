from fastembed import TextEmbedding

print("Downloading embedding models to local cache...")
model = TextEmbedding()  # This triggers the download
print("✅ Models cached successfully!")
