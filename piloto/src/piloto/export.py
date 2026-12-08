from pathlib import Path
import pandas as pd

# Diretório principal do projeto
BASE_DIR = Path(__file__).resolve().parents[2]
# Ler dataset
input_path = BASE_DIR / "data" / "processed" / "amostra_persuade.csv"
df = pd.read_csv(input_path)

# Selecionar as colunas necessárias
colunas = [
    "essay_id",
    "full_text",
    "assignment",
    "source_text",
    "holistic_essay_score"
]

# Criar dataset para o piloto
dataset = df[colunas].copy()

# Guardar dataset exportado
output_path = BASE_DIR / "data" / "processed" / "amostra_export.csv"
dataset.to_csv(output_path, index=False)
