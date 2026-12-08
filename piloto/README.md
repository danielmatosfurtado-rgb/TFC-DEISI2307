# Teste Piloto — PERSUADE 2.0

## 1. Objetivo

Este projeto contém o código desenvolvido para testar as principais etapas do pipeline experimental do TFC.

O objetivo foi testar as etapas de preparação e anonimização dos dados, execução de um modelo de linguagem local e análise das classificações produzidas.

O piloto foi realizado com o dataset público PERSUADE 2.0 e o modelo Qwen 2.5 3B, através do Ollama. Trata-se de um teste preliminar de implementação, não das experiências principais do TFC.

## 2. Origem e preparação dos dados

Foi utilizado o dataset **PERSUADE 2.0**, disponível no seguinte repositório:

https://github.com/scrosseye/persuade_corpus_2.0

A partir deste repositório foram obtidos dois ficheiros:

- **Training Set:** `persuade_corpus_2.0_train.csv`, identificado através da ligação disponibilizada no README do repositório. O nome foi alterado para `persuade_corpus_2.0.csv` para utilização no projeto.
- **Rubrica:** `sat_rubric_only_source_based.pdf`.

Ambos os ficheiros devem ser colocados na pasta `data/raw/` do projeto, onde também se encontra um ficheiro Markdown com a descrição das colunas do dataset. Os dados e a rubrica não são incluídos no repositório GitHub e devem ser obtidos separadamente a partir da fonte original.

## 3. Execução do pipeline

O pipeline deve ser executado pela seguinte ordem:

### 3.1. Notebook — seleção da amostra

O primeiro passo consiste em executar o notebook utilizado para selecionar aleatoriamente 30 ensaios do Training Set, preparando a amostra que será posteriormente utilizada pelo pipeline. O notebook inclui também código para apresentar os resultados das métricas após a execução do pipeline.

### 3.2. `export.py`

Seleciona e organiza as colunas necessárias do ficheiro com a amostra, criando o dataset de entrada para as etapas seguintes.

### 3.3. `anonymize.py`

Aplica a pseudonimização dos identificadores e remove informação identificativa presente nos textos, produzindo a amostra anonimizada utilizada na avaliação.

### 3.4. `runner.py`

Executa a avaliação dos ensaios através do modelo Qwen 2.5 3B, utilizando a rubrica como referência. Guarda os resultados individuais em ficheiros JSON e reúne todos os resultados num único ficheiro Parquet.

### 3.5. `metrics.py`

Analisa os resultados produzidos pelo modelo e calcula as métricas utilizadas para avaliar a concordância entre as classificações do modelo e as classificações de referência.

## 4. Configuração

As configurações do piloto encontram-se em:

`configs/piloto_qwen.yaml`

Este ficheiro define, entre outros parâmetros, o modelo utilizado, o endereço do Ollama, a temperatura, os caminhos dos ficheiros de entrada e saída e a localização da rubrica.

## 5. Ficheiros gerados

Os ficheiros produzidos ao longo do pipeline são guardados nas seguintes localizações:

- `data/processed/`: contém a amostra inicial de 30 ensaios, a amostra com as colunas selecionadas e a amostra anonimizada.
- `results/raw/`: contém os resultados individuais da avaliação, guardados em ficheiros JSON.
- `results/processed/`: contém os resultados reunidos num único ficheiro Parquet e os resultados das métricas calculadas, guardados em ficheiros JSON.