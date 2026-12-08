

from pathlib import Path
import json
import yaml
import pandas as pd
from sklearn.metrics import mean_absolute_error, cohen_kappa_score


# Caminhos do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "piloto_qwen.yaml"


# Ler configurações
with open(CONFIG_PATH, "r", encoding="utf-8") as ficheiro:
    config = yaml.safe_load(ficheiro)


# Caminho dos resultados
processed_dir = PROJECT_ROOT / config["processed_results_path"]

input_file = processed_dir / "resultados_qwen.parquet"
output_file = processed_dir / "metricas_qwen.json"


# Ler resultados do runner
df = pd.read_parquet(input_file)


# Considerar apenas avaliações bem-sucedidas
df = df[df["status"] == "success"].copy()

# Remover resultados sem classificação
df = df.dropna(subset=["nota_ia", "nota_referencia"])

if df.empty:
    raise ValueError("Não existem avaliações válidas para calcular as métricas.")


# Obter classificações
y_real = df["nota_referencia"].astype(int)
y_pred = df["nota_ia"].astype(int)


# Calcular métricas
exact_agreement = (y_real == y_pred).mean() * 100

mae = mean_absolute_error(y_real, y_pred)

qwk = cohen_kappa_score(
    y_real,
    y_pred,
    weights="quadratic"
)


# Organizar resultados
metricas = {
    "numero_ensaios": len(df),
    "exact_agreement": round(exact_agreement, 2),
    "mae": round(mae, 3),
    "qwk": round(qwk, 3)
}


# Guardar métricas em JSON
with open(output_file, "w", encoding="utf-8") as ficheiro:
    json.dump(metricas, ficheiro, ensure_ascii=False, indent=4)


# Mostrar resultados
print("\nMétricas do piloto:")
print(f"Ensaios avaliados: {len(df)}")
print(f"Exact Agreement: {exact_agreement:.2f}%")
print(f"MAE: {mae:.3f}")
print(f"QWK: {qwk:.3f}")

print(f"\nResultados guardados em: {output_file}")
