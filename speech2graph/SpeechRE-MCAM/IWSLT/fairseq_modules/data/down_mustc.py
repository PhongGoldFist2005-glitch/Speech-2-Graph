import kagglehub

path = kagglehub.dataset_download(
    "sebaeymohamed/must-c-en-ar"
)

print("Dataset path:", path)