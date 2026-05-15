# ARMG-CTOP Blockchain Integration

Blockchain integrated **directly inside** the Adaptive Robust Hybrid Search (ARHS) algorithm for the Multi-Depot Green Capacitated Team Orienteering Problem under uncertainty.

Based on: *"Adaptive Robust Green Capacitated Team Orienteering with Multi-Depot Flexibility and Low-Emission Zones"* (Sayin, 2025)

---

## What Makes This Different

Standard blockchain projects log final results after the fact.

This project logs **every single algorithmic decision in real time** as ARHS executes:

| What happens in the algorithm | What gets written on-chain |
|---|---|
| ARHS starts, initial robust plan built | `startRun` + `logInitialRoute` |
| Truck travels arc (i→j), travel time revealed | `logArrivalEvent` with theta_tau, budget shrink |
| Emissions on arc revealed | theta_x, theta_l, carbon budgets updated |
| Service at node complete, demand/reward revealed | `logServiceCompletion` with theta_q, theta_s, theta_pi |
| Suffix re-optimised with smaller budgets | `logReoptimization` with old/new suffix |
| Run finishes | `completeRun` with realized reward + emissions |

The blockchain is an **active witness** to every decision, not a post-operation log.

---

## Architecture

```
ARHS Optimizer (Python)
        │
        │  calls at every step
        ▼
BlockchainLogger (python/blockchain_logger.py)
        │
        │  Web3.py transactions
        ▼
ARMGCTOPChain.sol (Solidity 0.8.19)
        │
        │  on Hardhat local node (free)
        ▼
Immutable on-chain audit trail
```

---

## Key Implementation Details

**TopGamma operator** (paper formula C1) — implemented in `optimizer.py`:
```python
def top_gamma(values, gamma):
    sorted_vals = sorted(values, reverse=True)
    result = sum(sorted_vals[:floor(gamma)])
    result += frac(gamma) * sorted_vals[floor(gamma)]
    return result
```

**Budget shrinking** (paper formulas D1–D7) — applied at every event:
```python
# D1: theta_tau = [(tau_realized - tau_nominal) / delta_tau]+
theta_tau = max(0, (realized - nominal) / deviation)
# D2: Gamma_tau_rem = max(0, Gamma_tau_rem - theta_tau)
new_gamma = max(0, old_gamma - theta_tau)
```

**Robust feasibility check** (paper formulas C2–C5) — using TopGamma:
```python
wc_duration = nominal_travel + top_gamma(travel_devs, gamma_tau_rem)
            + nominal_service + top_gamma(service_devs, gamma_s_rem)
assert wc_duration <= remaining_time
```

---

## Quick Start

```bash
npm install
pip install -r requirements.txt
npx hardhat compile

# Terminal 1
npx hardhat node

# Terminal 2
npx hardhat run scripts/deploy.js --network localhost
python -m python.demo
```

---

## Free Platform

Runs on a local Hardhat node — completely free, no gas costs, no testnet faucet needed.
Production deployment: Polygon Mumbai testnet (free) or Hyperledger Fabric (enterprise).
