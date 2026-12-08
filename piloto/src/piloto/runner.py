from pathlib import Path
import json
import time
import yaml
import requests
import pandas as pd
from pypdf import PdfReader


# Caminhos do projeto
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "piloto_qwen.yaml"


# Ler configurações
with open(CONFIG_PATH, "r", encoding="utf-8") as ficheiro:
    config = yaml.safe_load(ficheiro)

MODEL = config["model"]
OLLAMA_URL = config["ollama_url"]
TEMPERATURE = config["temperature"]
TIMEOUT = config["timeout"]
RANDOM_STATE = config["random_state"]


# Definir caminhos
input_path = PROJECT_ROOT / config["input_path"]
rubric_path = PROJECT_ROOT / config["rubric_path"]

raw_dir = PROJECT_ROOT / config["raw_results_path"]
processed_dir = PROJECT_ROOT / config["processed_results_path"]

raw_dir.mkdir(parents=True, exist_ok=True)
processed_dir.mkdir(parents=True, exist_ok=True)


# Ler dataset
df = pd.read_csv(input_path, dtype={"essay_id": "string"})


# Extrair rubrica
reader = PdfReader(rubric_path)

rubrica = ""

for pagina in reader.pages:
    rubrica += (pagina.extract_text() or "") + "\n"


# Guardar resultados
resultados = []

def gerar_com_retry(payload, max_tentativas=3):
    url = f"{OLLAMA_URL}/api/generate"

    for tentativa in range(1, max_tentativas + 1):
        try:
            resposta = requests.post(
                url,
                json=payload,
                timeout=(10, 100)
            )

            resposta.raise_for_status()

            return resposta.json()

        except (
            requests.exceptions.Timeout,
            requests.exceptions.ConnectionError,
            requests.exceptions.HTTPError
        ) as erro:

            # Não repetir erros HTTP que não sejam 5xx
            if isinstance(erro, requests.exceptions.HTTPError):
                codigo = erro.response.status_code

                if codigo < 500:
                    raise

            if tentativa == max_tentativas:
                raise

            espera = 5 * tentativa
            print(
                f"Erro na tentativa {tentativa}/{max_tentativas}. "
                f"Nova tentativa em {espera} segundos..."
            )

            time.sleep(espera)


# Avaliar cada ensaio
for i, ensaio in df.iterrows():

    essay_id = ensaio["essay_id"]

    print(f"A avaliar ensaio {i + 1}/{len(df)}...")

    assignment = "" if pd.isna(ensaio["assignment"]) else str(ensaio["assignment"])
    source_text = "" if pd.isna(ensaio["source_text"]) else str(ensaio["source_text"])
    full_text = "" if pd.isna(ensaio["full_text"]) else str(ensaio["full_text"])

    # Preparar prompt
    prompt = f"""
És um avaliador de ensaios académicos.

A tua tarefa é atribuir uma classificação global ao ensaio,
numa escala de 1 a 6, de acordo com a rubrica fornecida.

Segue estes passos durante a avaliação:

1. Analisa a qualidade da argumentação e o desenvolvimento do ponto de vista.
2. Avalia a utilização de exemplos e evidências dos textos de referência.
3. Considera a organização, a coerência e a progressão das ideias.
4. Avalia o vocabulário e a variedade das estruturas frásicas.
5. Considera os erros gramaticais e de escrita.
6. Compara a qualidade global do ensaio com as descrições dos níveis da rubrica e escolhe o nível que melhor corresponde ao desempenho apresentado.

Instruções importantes:
- Utiliza os descritores da rubrica para justificar a classificação.
- Não atribuas uma classificação elevada apenas porque o ensaio apresenta uma opinião clara.
- Não penalizes duas vezes a mesma falha.
- Não inventes evidências ou características que não estejam presentes no ensaio.
- A classificação deve refletir a qualidade efetivamente demonstrada.

Antes de atribuir a classificação final:

1. Analisa o ensaio segundo os aspetos definidos na rubrica.
2. Compara o desempenho apresentado com os descritores das seis classificações.
3. Identifica as características que justificam uma classificação mais elevada ou mais baixa.
4. Distingue os níveis adjacentes, especialmente quando o desempenho se encontra próximo do limite entre duas classificações.
5. Escolhe a classificação cujo descritor melhor corresponde ao desempenho global do ensaio.

Não assumas que a classificação deve ser intermédia.
Não atribuas a mesma classificação a diferentes ensaios apenas por apresentarem algumas características semelhantes.
Utiliza toda a escala de 1 a 6 quando o desempenho dos ensaios o justificar.

A classificação final deve refletir exclusivamente a qualidade demonstrada no ensaio, de acordo com a rubrica.

RUBRICA:
{rubrica}

Utiliza esta rubrica como principal referência para atribuir a classificação.
Compara o desempenho do ensaio com os descritores de cada nível (1 a 6),
considerando todos os aspetos avaliados.

ENUNCIADO DO TRABALHO:
{assignment}

Este é o enunciado que foi apresentado ao aluno. Utiliza-o para compreender
o que era pedido, quais os objetivos do trabalho e que elementos deveriam
estar presentes na resposta. Verifica se o ensaio responde ao tema e cumpre
as instruções do enunciado.

TEXTOS DE REFERÊNCIA:
{source_text}

Estes são os textos disponibilizados ao aluno para realizar o trabalho.
Utiliza-os para compreender a informação e as fontes que estavam disponíveis.
Verifica se o ensaio utiliza evidências relevantes desses textos para apoiar
os seus argumentos, quando tal é exigido pelo enunciado.

ENSAIO:
{full_text}

Este é o texto escrito pelo aluno e o objeto principal da avaliação.
Avalia exclusivamente o conteúdo apresentado neste ensaio, considerando
a sua argumentação, utilização de evidências, organização, coerência,
vocabulário e correção linguística, de acordo com a rubrica.



Atribui uma classificação inteira de 1 a 6 e apresenta uma justificação.

Responde exclusivamente em formato JSON:
{{
    "nota_ia": 1,
    "justificacao": "Justificação da classificação."
}}
"""

    # Preparar pedido
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {
            "temperature": TEMPERATURE,
            "seed": RANDOM_STATE
        }
    }

    inicio = time.perf_counter()

    nota_ia = None
    justificacao = None
    tokens_in = None
    tokens_out = None
    erro = None

    try:
        dados_ollama = gerar_com_retry(payload)
        dados_ia = json.loads(dados_ollama["response"])

        nota_ia = dados_ia["nota_ia"]
        justificacao = dados_ia["justificacao"]

        # Validar classificação
        if (
            not isinstance(nota_ia, int)
            or isinstance(nota_ia, bool)
            or not 1 <= nota_ia <= 6
        ):
            raise ValueError("Classificação inválida.")

        if not isinstance(justificacao, str) or not justificacao.strip():
            raise ValueError("Justificação inválida.")

        status = "success"

        tokens_in = dados_ollama.get("prompt_eval_count")
        tokens_out = dados_ollama.get("eval_count")
        latencia_ms = dados_ollama.get("total_duration", 0) / 1_000_000

    except Exception as e:
        status = "error"
        erro = str(e)
        latencia_ms = (time.perf_counter() - inicio) * 1000

        print(f"Erro no ensaio {essay_id}: {erro}")

    # Guardar JSON individual
    resultado_raw = {
        "essay_id": str(essay_id),
        "model": MODEL,
        "nota_ia": nota_ia,
        "justificacao": justificacao,
        "status": status,
        "erro": erro
    }

    raw_file = raw_dir / f"ensaio_{i + 1:02d}.json"

    with open(raw_file, "w", encoding="utf-8") as ficheiro:
        json.dump(resultado_raw, ficheiro, ensure_ascii=False, indent=4)

    # Guardar resultado estruturado
    resultados.append({
        "essay_id": str(essay_id),
        "model": MODEL,
        "nota_ia": nota_ia,
        "nota_referencia": ensaio["holistic_essay_score"],
        "justificacao": justificacao,
        "latencia_ms": latencia_ms,
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
        "temperature": TEMPERATURE,
        "seed": RANDOM_STATE,
        "status": status,
        "erro": erro
    })


# Criar DataFrame
resultados_df = pd.DataFrame(resultados)


# Guardar Parquet
output_file = processed_dir / "resultados_qwen.parquet"

resultados_df.to_parquet(output_file, index=False)


print("\nAvaliação concluída.")
print(f"Total de ensaios: {len(df)}")
print(f"Resultados JSON: {raw_dir}")
print(f"Resultados Parquet: {output_file}")