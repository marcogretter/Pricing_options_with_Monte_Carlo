# Prima di eseguire il codice fai i seguenti passaggi:
# 1) In basso a dx schiaccia su 3.12.0 e seleziona l'ambiente virtuale
""" 2) scrivi su terminale:
rm -rf venv
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install scipy numpy pandas matplotlib
"""
# 3) Su terminale: python -c "import scipy; print(scipy.__version__)"
# 4) Se al precedente comando ti dà qualcosa del tipo 1.16.3 allora OK,
#    altrimenti chiedi a chat

import platform
import sys

# Controllo architettura
arch = platform.machine()
if arch != 'arm64':
    raise SystemError(f"⚠️ Python non è ARM (arch={arch}). "
                      f"Probabile esecuzione in modalità Rosetta.\n"
                      f"Soluzione: riapri VS Code senza Rosetta e attiva la venv.")

# Controllo SciPy
try:
    import scipy
except Exception as e:
    raise ImportError(f"❌ SciPy non si importa correttamente: {e}\n"
                      f"Risoluzione consigliata:\n"
                      f"    pip uninstall -y scipy\n"
                      f"    pip install --no-cache-dir scipy") 

print("✔️ Ambiente OK (ARM + SciPy)")


import math as mt
from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt

print("\n")


# Verifica che scipy sia installato correttamente: scrivi su terminale: python -c "import scipy; print(scipy.__version__)"
# Scegli in basso a destra l'interprete python corretto (quello del tuo ambiente virtuale se lo usi)


def BS_call(S, K, T, t, r, sigma):
    d1 = (mt.log(S/K) + (r + 0.5 * sigma**2)*(T - t)) / (sigma * mt.sqrt(T-t))
    d2 = d1 - sigma * mt.sqrt(T-t)
    return S*norm.cdf(d1) - K*mt.exp(-r*(T-t))*norm.cdf(d2)


def BS_put(S, K, T, t, r, sigma):
    d1 = (mt.log(S/K) + (r + 0.5 * sigma**2)*(T - t)) / (sigma * mt.sqrt(T-t))
    d2 = d1 - sigma * mt.sqrt(T-t)
    return K*mt.exp(-r*(T-t))*norm.cdf(-d2) - S*norm.cdf(-d1)


S = 100
K = 100
T = 1
t = 0
r = 0.05
sigma = 0.2
Nsim = 100000
Nstep = 252


# Black-Scholes con formule dalla teoria
print("BS Call:", BS_call(S, K, T, t, r, sigma))
print("BS Put:", BS_put(S, K, T, t, r, sigma), "\n")

# Black-Scholes with Monte Carlo: variance reduction techniques:
np.random.seed(5)
# Creo una matrice Nsim x Nstep di numeri casuali standard normali N(0,1)
Z = np.random.randn(int(Nsim), int(Nstep))
# print(Z.shape)  # Stampo la grandezza di Z per capire quanto è grande
dt = (T-t)/Nstep
logR = (r - 0.5*(sigma**2))*dt + sigma * np.sqrt(dt) * Z
logS = np.hstack([mt.log(S) * np.ones((Nsim, 1)), mt.log(S) + np.cumsum(logR, axis=1)])
ST = np.exp(logS)

# Ora prendo solo l'ultima colonna di ST e ci calcolo i payoff:

FP = ST[:, -1]  # FP = final prices
PO_call = np.maximum(FP - K, 0)
PO_put = np.maximum(K - FP, 0)
MC_Call = mt.exp(-r*(T-t)) * np.mean(PO_call)
MC_Put = mt.exp(-r*(T-t)) * np.mean(PO_put)
MC_SE_Call = mt.exp(-r*(T-t)) * np.std(PO_call) / np.sqrt(Nsim)
MC_SE_Put = mt.exp(-r*(T-t)) * np.std(PO_put) / np.sqrt(Nsim)

print("Prezzo naive MC Call:", MC_Call, "SE:", MC_SE_Call)
print("Prezzo naive MC Put:", MC_Put, "SE:", MC_SE_Put, "\n")

# Plot of a few Monte Carlo paths created

# Monte Carlo with antithetic variates:

np.random.seed(5)
# Creo una matrice Nsim x Nstep di numeri casuali standard normali N(0,1)
Nsim2 = int(Nsim/2)
Z2 = np.random.randn(int(Nsim2), int(Nstep))
# print(Z2.shape)  # Stampo la grandezza di Z per capire quanto è grande
dt = (T-t)/Nstep
logR1 = (r - 0.5*(sigma**2))*dt + sigma * np.sqrt(dt) * Z2
logR2 = (r - 0.5*(sigma**2))*dt - sigma * np.sqrt(dt) * Z2
logS1 = np.hstack([mt.log(S) * np.ones((Nsim2, 1)), mt.log(S) + np.cumsum(logR1, axis=1)])
logS2 = np.hstack([mt.log(S) * np.ones((Nsim2, 1)), mt.log(S) + np.cumsum(logR2, axis=1)])
ST1 = np.exp(logS1)
ST2 = np.exp(logS2)

FP1 = ST1[:, -1]  # payoff della prima matrice
FP2 = ST2[:, -1]  # payoff della seconda matrice
PO_antithetic_call1 = np.maximum(FP1 - K, 0)
PO_antithetic_call2 = np.maximum(FP2 - K, 0)

PO_antithetic_put1 = np.maximum(K - FP1, 0)
PO_antithetic_put2 = np.maximum(K - FP2, 0)

PO_antithetic_call = 0.5 * (PO_antithetic_call1 + PO_antithetic_call2)
PO_antithetic_put = 0.5 * (PO_antithetic_put1 + PO_antithetic_put2)

MC_Call_Antithetic = mt.exp(-r*(T-t))*np.mean(PO_antithetic_call)
MC_Call_SE_Antithetic = mt.exp(-r*(T-t))*np.std(PO_antithetic_call)/np.sqrt(Nsim2)

MC_Put_Antithetic = mt.exp(-r*(T-t))*np.mean(PO_antithetic_put)
MC_Put_SE_Antithetic = mt.exp(-r*(T-t))*np.std(PO_antithetic_put)/np.sqrt(Nsim2)

print("Prezzo Antithetic MC Call:", MC_Call_Antithetic, "SE:", MC_Call_SE_Antithetic)
print("Prezzo Antithetic MC Put:", MC_Put_Antithetic, "SE:", MC_Put_SE_Antithetic, "\n")

# Confronto dei due metodi rispetto a BS:

np.random.seed(5)
Ns = (10 ** np.linspace(3, 5, 21)).round().astype(np.int32)

errors_naive = np.zeros(len(Ns))
errors_ant = np.zeros(len(Ns))

for k, N in enumerate(Ns):

    # Naive:
    M = np.random.randn(N)
    st = S * np.exp((r - 0.5 * sigma**2)*(T-t) + sigma * np.sqrt(T-t) * M)
    payoff = np.maximum(st - K, 0)
    price_naive = np.exp(-r*(T-t)) * np.mean(payoff)

    errors_naive[k] = abs(price_naive - BS_call(S, K, T, t, r, sigma))

    # Antithetic:
    M2 = np.random.randn(N//2)
    st1 = S * np.exp((r - 0.5*sigma**2)*(T-t) + sigma*np.sqrt(T-t) * M2)
    st2 = S * np.exp((r - 0.5*sigma**2)*(T-t) + sigma*np.sqrt(T-t) * (-M2))

    pay_ant = 0.5 * (np.maximum(st1 - K, 0) +
                     np.maximum(st2 - K, 0))

    price_ant = np.exp(-r*(T-t)) * np.mean(pay_ant)

    errors_ant[k] = abs(price_ant - BS_call(S, K, T, t, r, sigma))


plt.loglog(Ns, errors_naive, '-o', label="Naïve MC")
plt.loglog(Ns, errors_ant,   '-x', label="Antithetic MC")

plt.xlabel("Number of simulations N")
plt.ylabel("Absolute error")
plt.title("Convergence: Naïve vs Antithetic")
plt.grid(True, which="both", ls="--")
plt.legend()
plt.figure(1)

# Plot delle traiettorie naive

nPathsToShow = 10
tgrid = np.linspace(t, T, Nstep + 1)

plt.figure(figsize=(10, 6))
colors = plt.cm.tab10.colors

for k in range(nPathsToShow):
    plt.plot(tgrid, ST[k, :], '-', color=colors[k], linewidth=1.5, label=f'Path {k+1}')

plt.xlabel('Time')
plt.ylabel('Asset price $S_t$')
plt.title('Naive GBM Paths')
plt.grid(True)
plt.figure(2)

# Plot delle traiettorie antitetiche (paired)

nPairsToShow = 10
tgrid = np.linspace(t, T, Nstep + 1)

plt.figure(figsize=(10, 6))
colors = plt.cm.tab10.colors

for k in range(nPairsToShow):
    # percorso con +Z
    plt.plot(tgrid, ST1[k, :], '-', color=colors[k], linewidth=1.5,
             label=f'Path {k+1} (+Z)')
    
    # percorso con -Z
    plt.plot(tgrid, ST2[k, :], '--', color=colors[k], linewidth=1.5,
             label=f'Path {k+1} (-Z)')

plt.xlabel('Time')
plt.ylabel('Asset price $S_t$')
plt.title('Paired Antithetic GBM Paths')
plt.grid(True)
plt.figure(3)
plt.show()