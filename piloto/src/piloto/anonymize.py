from pathlib import Path
import pandas as pd
import hashlib
import hmac
import re
import secrets
import spacy

nlp = spacy.load("pt_core_news_lg")

# Diretório principal do projeto
BASE_DIR = Path(__file__).resolve().parents[2]

# Caminhos dos ficheiros
input_path = BASE_DIR / "data" / "processed" / "amostra_export.csv"
output_path = BASE_DIR / "data" / "processed" / "amostra_anonimizada.csv"
salt_path = BASE_DIR / "secrets" / "anon_salt.key"

# Criar ou carregar o segredo (salt)
if salt_path.exists():
    salt = salt_path.read_bytes()
else:
    salt = secrets.token_bytes(32)
    salt_path.write_bytes(salt)


# Ler dataset exportado
df = pd.read_csv(input_path)

# Verificar colunas necessárias
colunas_obrigatorias = [
    "essay_id",
    "full_text",
    "assignment",
    "source_text",
    "holistic_essay_score"
]

for coluna in colunas_obrigatorias:
    if coluna not in df.columns:
        raise ValueError(f"Coluna em falta: {coluna}")


# Pseudonimizar identificadores
def pseudonimizar_id(identificador):
    identificador = str(identificador)

    return hmac.new(
        salt,
        identificador.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


df["essay_id"] = df["essay_id"].apply(pseudonimizar_id)


# Remover identificadores do texto
def remover_identificadores(texto):

    if pd.isna(texto):
        return texto

    texto = str(texto)

    # Remover endereços de email
    texto = re.sub(
        r'\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b',
        '[EMAIL]',
        texto
    )

    # Remover números de telefone
    texto = re.sub(
        r'(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)',
        '[TELEFONE]',
        texto
    )

    # Remover números de aluno (ex.: a21234567)
    texto = re.sub(
        r'\ba2\d{7}\b',
        '[NUMERO_ALUNO]',
        texto,
        flags=re.IGNORECASE
    )

    # Remover URLs de repositórios
    texto = re.sub(
        r'https?://\S+|www\.\S+',
        '[URL]',
        texto
    )
    # Remover nomes de pessoas
    doc = nlp(texto)
    for entidade in reversed(doc.ents):
        if entidade.label_ == "PER":
            texto = (
                texto[:entidade.start_char]
                + "[NOME]"
                + texto[entidade.end_char:]
            )

    return texto


df["full_text"] = df["full_text"].apply(remover_identificadores)


# Guardar dataset pseudonimizado
df.to_csv(output_path, index=False)

print("Dataset pseudonimizado e preparado.")
print(f"Total de ensaios: {len(df)}")
