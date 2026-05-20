import pandas as pd
import os

ARQUIVO_PRINCIPAL = "data/raw/data2.csv"                # arquivo com Ra, Pr, ...
PASTA_LOCAIS      = "data/raw/local_nu/"               # pasta com os *_local_nusselt.csv
ARQUIVO_SAIDA     = "data/processed/dataset_processado.csv"  # arquivo de saída

resultados = []

# Lê o arquivo principal
principal = pd.read_csv(ARQUIVO_PRINCIPAL)

print(f"Arquivo principal carregado: {len(principal)} linhas")
print("Processando...")

for i, linha in principal.iterrows():
    Ra = linha["Ra"]
    Pr = linha["Pr"]
    id = linha["id"]

    # Monta o nome do arquivo local esperado
    # ex: "100e02_100e-03_qualquercoisa" -> "100e02_100e-03_local_nusselt.csv"
    partes       = id.split("_")
    nome_arquivo = partes[0] + "_" + partes[1] + "_local_nusselt.csv"
    caminho      = os.path.join(PASTA_LOCAIS, nome_arquivo)

    # Verifica se o arquivo existe
    if not os.path.exists(caminho):
        print(f"  [aviso] arquivo não encontrado: {nome_arquivo}")
        continue

    # Lê o arquivo local e combina com Ra e Pr
    local = pd.read_csv(caminho)

    for j, linha_local in local.iterrows():
        resultados.append({
            "Ra":            Ra,
            "Pr":            Pr,
            "y_coord":       linha_local["y_coord"],
            "Nusselt_left":  linha_local["Nusselt_left"],
            "Nusselt_right": linha_local["Nusselt_right"],
        })

# Salva tudo em um único CSV
saida = pd.DataFrame(resultados)
saida.to_csv(ARQUIVO_SAIDA, index=False)

print(f"\nPronto! {len(saida)} linhas salvas em '{ARQUIVO_SAIDA}'")