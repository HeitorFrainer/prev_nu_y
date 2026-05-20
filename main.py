import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 35481.33892335753,4.140817753493884,0.6891500204,-4.83084502785666,0.910078863971354
# 100.0,0.001,0.0012000000423999999,-0.9618323030701251,1.039858525138799

Ra      = 35481.33892335753
Pr      = 4.140817753493884
y_coord = 0.6891500204

# carregar o modelo
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.rede = nn.Sequential(
            nn.Linear(3, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, x):
        return self.rede(x)


modelo = MLP()
modelo.load_state_dict(torch.load("model/modelo_nusselt.pth"))
modelo.eval()

print("Modelo carregado")


# recriar o scaler utilizado no treino
df = pd.read_csv("data/processed/dataset_processado.csv")

scaler_x = StandardScaler()
scaler_y = StandardScaler()

df["log_Ra"] = np.log10(df["Ra"])
df["log_Pr"] = np.log10(df["Pr"])

scaler_x.fit(df[["log_Ra", "log_Pr", "y_coord"]].values)
scaler_y.fit(df[["Nusselt_left", "Nusselt_right"]].values)


# previsão
entrada = scaler_x.transform([[np.log10(Ra), np.log10(Pr), y_coord]])
entrada = torch.tensor(entrada, dtype=torch.float32)

with torch.no_grad():
    resultado = modelo(entrada)
    resultado = scaler_y.inverse_transform(resultado.numpy())

print("\nResultado")
print(f"  Ra:            {Ra}")
print(f"  Pr:            {Pr}")
print(f"  y_coord:       {y_coord}")
print(f"  Nusselt_left:  {resultado[0][0]:.4f}")
print(f"  Nusselt_right: {resultado[0][1]:.4f}")

# teste
from sklearn.metrics import mean_absolute_error, r2_score

x_real = df[["log_Ra", "log_Pr", "y_coord"]].values
y_real = df[["Nusselt_left", "Nusselt_right"]].values

x_norm = torch.tensor(scaler_x.transform(x_real), dtype=torch.float32)

with torch.no_grad():
    y_prev_norm = modelo(x_norm).numpy()

y_prev = scaler_y.inverse_transform(y_prev_norm)

mae_left  = mean_absolute_error(y_real[:, 0], y_prev[:, 0])
mae_right = mean_absolute_error(y_real[:, 1], y_prev[:, 1])
r2_left   = r2_score(y_real[:, 0], y_prev[:, 0])
r2_right  = r2_score(y_real[:, 1], y_prev[:, 1])

print("\nTeste (dataset completo)")
print(f"  MAE Nusselt_left:   {mae_left:.6f}")
print(f"  MAE Nusselt_right:  {mae_right:.6f}")
print(f"  R2  Nusselt_left:   {r2_left:.6f}")
print(f"  R2  Nusselt_right:  {r2_right:.6f}")
