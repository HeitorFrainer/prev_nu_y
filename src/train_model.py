import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

# device
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
print(f"device: {device}")

# hiperparametros
ARQUIVO        = "data/processed/dataset_processado.csv"
EPOCHS         = 15
BATCH_SIZE     = 512
LEARNING_RATE  = 0.001

# carregar e separar dados
df = pd.read_csv(ARQUIVO)
print(f"Dados carregados: {len(df)} linhas")

df["log_Ra"] = np.log10(df["Ra"])
df["log_Pr"] = np.log10(df["Pr"])

entradas = df[["log_Ra", "log_Pr", "y_coord"]].values
saidas   = df[["Nusselt_left", "Nusselt_right"]].values

# normalização
scaler_x = StandardScaler()
scaler_y = StandardScaler()

entradas = scaler_x.fit_transform(entradas)
saidas   = scaler_y.fit_transform(saidas)


# treino(70%) , validação(10%) , teste(20%)
x_temp,   x_teste,   y_temp,   y_teste   = train_test_split(entradas, saidas, test_size=0.20, random_state=42)
x_treino, x_valid,   y_treino, y_valid   = train_test_split(x_temp,   y_temp, test_size=0.125, random_state=42)

print(f"Treino:    {len(x_treino):>7} linhas  (70%)")
print(f"Validação: {len(x_valid):>7} linhas  (10%)")
print(f"Teste:     {len(x_teste):>7} linhas  (20%)")


# dataset e dataloader
class MeuDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


treino_loader = DataLoader(MeuDataset(x_treino, y_treino), batch_size=BATCH_SIZE, shuffle=True)
valid_loader  = DataLoader(MeuDataset(x_valid,  y_valid),  batch_size=BATCH_SIZE)
teste_loader  = DataLoader(MeuDataset(x_teste,  y_teste),  batch_size=BATCH_SIZE)


# modelo(MLP)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(3, 128),   # 3 entradas: Ra, Pr, y_coord
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),   # 2 saídas: Nusselt_left, Nusselt_right
        )

    def forward(self, x):
        return self.rede(x)


modelo     = MLP()
criterio   = nn.MSELoss()
otimizador = torch.optim.Adam(modelo.parameters(), lr=LEARNING_RATE)

print(f"\nModelo criado\n{modelo}\n")


#  loop de treino

print("Loop de Treino")
for epoch in range(1, EPOCHS + 1):

    # --- treino ---
    modelo.train()
    perda_treino = 0
    for x_batch, y_batch in treino_loader:
        otimizador.zero_grad()
        previsao = modelo(x_batch)
        perda    = criterio(previsao, y_batch)
        perda.backward()
        otimizador.step()
        perda_treino += perda.item()

    # validação
    modelo.eval()
    perda_valid = 0
    with torch.no_grad():
        for x_batch, y_batch in valid_loader:
            previsao   = modelo(x_batch)
            perda      = criterio(previsao, y_batch)
            perda_valid += perda.item()

    print(f"  Época {epoch:3d}/{EPOCHS} "
          f"| Perda treino: {perda_treino/len(treino_loader):.4f} "
          f"| Perda validação: {perda_valid/len(valid_loader):.4f}")


# salvar modelo

torch.save(modelo.state_dict(), "model/modelo_nusselt.pth")
print("\nModelo salvo em 'modelo/model_nusselt.pth'")


# avaliação

print("\nAvaliação no conjunto de teste (20% nunca visto)")

modelo.eval()
y_prev_list = []
with torch.no_grad():
    for x_batch, _ in teste_loader:
        previsao = modelo(x_batch)
        y_prev_list.append(previsao.numpy())

y_prev_norm = np.vstack(y_prev_list)

# Volta para a escala original
y_prev_real = scaler_y.inverse_transform(y_prev_norm)
y_real      = scaler_y.inverse_transform(y_teste)

mae_left  = mean_absolute_error(y_real[:, 0], y_prev_real[:, 0])
mae_right = mean_absolute_error(y_real[:, 1], y_prev_real[:, 1])

print(f"  MAE Nusselt_left:  {mae_left:.4f}")
print(f"  MAE Nusselt_right: {mae_right:.4f}")

# Avaliação no conjunto de teste (20% nunca visto)
# MAE Nusselt_left:  0.0316
# MAE Nusselt_right: 0.0403